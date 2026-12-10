// LEO packet adapter with optional Phase 3 QoS. All packet events, queues and transports belong to ns-3.
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include <fstream>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "class_routing.h"
#include <tuple>

namespace leo {
using namespace ns3;

class PacketId : public Tag {
public:
  uint64_t value = 0;
  static TypeId GetTypeId() {
    static TypeId tid = TypeId("leo::PacketId").SetParent<Tag>().AddConstructor<PacketId>();
    return tid;
  }
  TypeId GetInstanceTypeId() const override { return GetTypeId(); }
  uint32_t GetSerializedSize() const override { return 8; }
  void Serialize(TagBuffer b) const override { b.WriteU64(value); }
  void Deserialize(TagBuffer b) override { value = b.ReadU64(); }
  void Print(std::ostream& out) const override { out << value; }
};

class TransmissionId : public PacketId {
public:
  static TypeId GetTypeId() {
    static TypeId tid = TypeId("leo::TransmissionId").SetParent<Tag>().AddConstructor<TransmissionId>();
    return tid;
  }
  TypeId GetInstanceTypeId() const override { return GetTypeId(); }
};

// Invalidates every transmission overlapping a down transition, even if the
// link returns before reception. Point-to-point serialization itself finishes.
class LinkError : public ErrorModel {
public:
  bool active = false;
  double lossRate = 0.0;
  std::mt19937_64 rng{1};
  std::set<uint64_t> invalid;
  bool lastChannelLoss = false;
  bool DoCorrupt(Ptr<Packet> p) override {
    TransmissionId token;
    bool stale = p->PeekPacketTag(token) && invalid.erase(token.value) != 0;
    if (!active || stale) {
      lastChannelLoss = false;
      return true;
    }
    if (lossRate > 0.0 && std::uniform_real_distribution<double>(0.0, 1.0)(rng) < lossRate) {
      lastChannelLoss = true;
      return true;
    }
    lastChannelLoss = false;
    return false;
  }
  void DoReset() override {
    invalid.clear();
    lastChannelLoss = false;
  }
};

struct PacketRecord {
  uint32_t flow, size;
  uint8_t routeVariant = 0; // 0 = primary route, 1 = alternate route
  double created, ended = -1;
  std::string status = "in_flight", reason = "horizon";
  std::vector<uint32_t> path;
  int64_t createdNs = 0;
  bool deadlineResolved = false;
  bool expiredInFlight = false;
};
struct Flow {
  uint32_t id, src, dst, size, serviceClass=2;
  std::string protocol;
  double start, end, rate;
  uint64_t maxBytes, accepted = 0, received = 0, txSegments = 0, retransmissions = 0;
  uint64_t attempted = 0;
  uint32_t highSequence = 0;
  int64_t deadlineNs = -1;
  uint64_t udpGenerated = 0, udpDelivered = 0, udpDropped = 0, udpDeliveredBytes = 0;
  uint64_t onTime = 0, late = 0, deadlineDropped = 0, deadlineExpired = 0, overdueInFlight = 0;
  double splitAccumulator = 0.0;
  Ptr<Socket> socket;
  bool connected = false;
};
struct Link {
  uint32_t a, b, queue;
  uint64_t rate;
  bool active = false;
  double delay = 0;
  double appliedDelay = 0;
  double lossRate[2]{0.0, 0.0};
  double jitterMedian = 0.0, jitterSigma = 0.0, jitterStep = 0.02, jitterOffset = 0.0;
  std::mt19937_64 jitterRng{1};
  Ptr<PointToPointNetDevice> dev[2];
  Ptr<LinkError> error[2]; // receiver-side error model
  uint32_t interface[2];
  Ipv4Address address[2];
  std::map<uint64_t, Ptr<const Packet>> flying[2]; // sender direction
};
struct Snapshot { double time; std::map<uint32_t, double> links; };

class Engine {
public:
  NodeContainer nodes;
  std::vector<Link> links;
  std::vector<Flow> flows;
  std::vector<Ptr<Socket>> receivers;
  std::vector<Snapshot> snapshots;
  std::vector<Ptr<IdentityRouting>> routes;
  std::vector<Ipv4Address> identities;
  std::map<uint64_t, PacketRecord> packets;
  std::map<uint32_t, uint32_t> flowIndexById;
  std::map<std::tuple<uint32_t,uint32_t,uint32_t>, uint32_t> nextHops;
  std::map<std::tuple<uint32_t,uint8_t,uint32_t,uint32_t>, uint32_t> flowNextHops;
  std::map<uint32_t,double> flowSplits;
  std::ofstream events, udp, tcp;
  double duration;
  uint64_t nextPacket = 0, nextTransmission = 0;
  uint32_t mtu, ttl;
  bool qos=false, classRouting=false, telemetryV2=false;
  uint32_t schedulerMode=0;
  std::array<uint32_t,3> weights{4,2,1};
  std::array<uint32_t,3> dynamicWeights{4,2,1};
  uint32_t quantum=1500;

  double Now() const { return Simulator::Now().GetSeconds(); }
  void Event(const std::string& kind, int64_t item, int64_t a, int64_t b,
             double value, const std::string& detail = "-") {
    events << Now() << '\t' << kind << '\t' << item << '\t' << a << '\t' << b
           << '\t' << value << '\t' << detail << '\n';
  }
  void Finish(Ptr<const Packet> p, const std::string& reason) {
    PacketId id;
    if (!p->PeekPacketTag(id)) return; // TCP is accounted by stream bytes and wire events
    auto& record = packets.at(id.value);
    if (record.status != "in_flight") return;
    record.status = "dropped"; record.reason = reason; record.ended = Now();
    auto& f = flows[flowIndexById.at(record.flow)];
    f.udpDropped++;
    if (record.expiredInFlight) {
      record.expiredInFlight = false;
      if (f.overdueInFlight > 0) f.overdueInFlight--;
    }
    if (f.deadlineNs >= 0 && !record.deadlineResolved) {
      record.deadlineResolved = true;
      f.deadlineDropped++;
    }
    Event("udp_dropped", record.flow, id.value, -1, record.size, reason);
  }
  void ExpireUdp(uint64_t id) {
    auto it = packets.find(id);
    if (it == packets.end()) return;
    auto& record = it->second;
    if (record.status != "in_flight" || record.deadlineResolved) return;
    record.deadlineResolved = true;
    record.expiredInFlight = true;
    auto& f = flows[flowIndexById.at(record.flow)];
    f.deadlineExpired++;
    f.overdueInFlight++;
  }
  void QueueDrop(uint32_t link, uint32_t dir, Ptr<const Packet> p) {
    const std::string reason = links[link].active ? "queue_overflow" : "link_down_queued";
    Finish(p, reason);
    Event("drop", link, dir, p->GetUid(), p->GetSize(), reason);
  }
  void QueueSize(uint32_t link, uint32_t dir, uint32_t, uint32_t count) {
    Event("queue", link, dir, -1, count);
  }
  void TxBegin(uint32_t link, uint32_t dir, Ptr<const Packet> p) {
    TransmissionId token;
    // Metadata only: each hop/attempt needs a fresh identity, including retransmissions.
    ConstCast<Packet>(p)->RemovePacketTag(token);
    token.value = nextTransmission++;
    p->AddPacketTag(token);
    links[link].flying[dir][token.value] = p;
    Event("tx", link, dir, p->GetUid(), p->GetSize());
    if(qos) Event("class_service", link, dir, ClassOf(p), p->GetSize());
  }
  void RxEnd(uint32_t link, uint32_t receiver, Ptr<const Packet> p) {
    TransmissionId token;
    if (p->PeekPacketTag(token)) links[link].flying[1-receiver].erase(token.value);
  }
  void RxDrop(uint32_t link, uint32_t receiver, Ptr<const Packet> p) {
    TransmissionId token;
    if (p->PeekPacketTag(token)) links[link].flying[1-receiver].erase(token.value);
    const std::string reason = links[link].error[receiver]->lastChannelLoss ? "channel_loss" : "link_down_in_flight";
    Finish(p, reason);
    Event("drop", link, 1-receiver, p->GetUid(), p->GetSize(), reason);
  }
  void IpDrop(const Ipv4Header&, Ptr<const Packet> p, Ipv4L3Protocol::DropReason reason,
              Ptr<Ipv4> ip, uint32_t interface) {
    std::string name = reason == Ipv4L3Protocol::DROP_TTL_EXPIRED ? "ttl_expired" :
                       reason == Ipv4L3Protocol::DROP_INTERFACE_DOWN ? "interface_down" :
                       reason == Ipv4L3Protocol::DROP_NO_ROUTE || reason == Ipv4L3Protocol::DROP_ROUTE_ERROR ? "no_route" : "ip_drop";
    Finish(p, name);
    Event("ip_drop", ip->GetObject<Node>()->GetId(), interface, p->GetUid(), reason, name);
  }
  void Forward(uint32_t node, const Ipv4Header&, Ptr<const Packet> p, uint32_t) {
    PacketId id;
    if (p->PeekPacketTag(id)) packets.at(id.value).path.push_back(node);
  }
  void ReceiveUdp(uint32_t index, Ptr<Socket> socket) {
    while (auto p = socket->Recv()) {
      PacketId id;
      if (!p->PeekPacketTag(id)) throw std::runtime_error("UDP packet lost its identity tag");
      auto& record = packets.at(id.value);
      if (record.status != "in_flight") throw std::runtime_error("Invalidated UDP packet delivered");
      record.status = "delivered"; record.reason = "-"; record.ended = Now();
      record.path.push_back(flows[index].dst);
      Event("udp_delivered", flows[index].id, id.value, -1, p->GetSize());
      auto& f = flows[index];
      f.received += p->GetSize();
      f.udpDelivered++;
      f.udpDeliveredBytes += p->GetSize();
      if (record.expiredInFlight) {
        record.expiredInFlight = false;
        if (f.overdueInFlight > 0) f.overdueInFlight--;
      }
      if (f.deadlineNs >= 0 && !record.deadlineResolved) {
        record.deadlineResolved = true;
        int64_t delayNs = Simulator::Now().GetNanoSeconds() - record.createdNs;
        if (delayNs <= f.deadlineNs + 1) f.onTime++;
        else f.late++;
      }
    }
  }
  void SendUdp(uint32_t index) {
    auto& f = flows[index];
    if (Now() >= f.end) return;
    const uint64_t id = nextPacket++;
    auto p = Create<Packet>(f.size);
    PacketId tag; tag.value = id; p->AddPacketTag(tag);
    ServiceClass service; service.value=f.serviceClass; p->AddPacketTag(service);
    FlowIdentity flowIdentity; flowIdentity.value=f.id; p->AddPacketTag(flowIdentity);
    const double ratio = std::clamp(flowSplits.count(f.id) ? flowSplits[f.id] : 1.0, 0.0, 1.0);
    f.splitAccumulator += ratio;
    uint8_t variant = 1;
    if (f.splitAccumulator >= 1.0) { variant = 0; f.splitAccumulator -= 1.0; }
    FlowRouteVariant routeVariant; routeVariant.value = variant; p->AddPacketTag(routeVariant);
    int64_t nowNs = Simulator::Now().GetNanoSeconds();
    if (f.deadlineNs >= 0) {
      AbsoluteDeadline deadline; deadline.value = uint64_t(nowNs + f.deadlineNs);
      p->AddPacketTag(deadline);
    }
    packets.emplace(id, PacketRecord{f.id, f.size, variant, Now(), -1, "in_flight", "horizon", {f.src}, nowNs, false, false});
    f.udpGenerated++;
    if (f.deadlineNs >= 0) {
      Simulator::Schedule(NanoSeconds(f.deadlineNs + 2), &Engine::ExpireUdp, this, id);
    }
    Event("udp_created", f.id, id, -1, f.size);
    f.attempted++;
    if (f.socket->SendTo(p, 0, InetSocketAddress(identities[f.dst], 9000+index)) < 0) Finish(p, "no_route");
    else f.accepted += f.size;
    // Integer sequence avoids cumulative floating point interval drift.
    double next = f.start + f.attempted * (f.size * 8.0 / f.rate);
    if (next < f.end && next < duration)
      Simulator::Schedule(Seconds(next) - Simulator::Now(), &Engine::SendUdp, this, index);
  }
  void ReceiveTcp(uint32_t index, Ptr<const Packet> p, const Address&) {
    flows[index].received += p->GetSize();
    Event("tcp_receive", flows[index].id, -1, -1, p->GetSize());
  }
  void TcpConnected(uint32_t index, Ptr<Socket>) { flows[index].connected = true; PumpTcp(index); }
  void TcpFailed(uint32_t index, Ptr<Socket>) { Event("tcp_connect_failed", flows[index].id, -1, -1, 0); }
  void TcpWritable(uint32_t index, Ptr<Socket>, uint32_t) { PumpTcp(index); }
  void PumpTcp(uint32_t index) {
    auto& f = flows[index];
    if (!f.connected || Now() >= f.end) return;
    while (f.accepted < f.maxBytes) {
      uint32_t size = std::min<uint64_t>(f.size, f.maxBytes-f.accepted);
      int sent = f.socket->Send(Create<Packet>(size));
      if (sent <= 0) break;
      f.accepted += sent;
    }
  }
  void StartTcp(uint32_t index) {
    auto& f = flows[index];
    f.socket->Connect(InetSocketAddress(identities[f.dst], 9000+index));
  }
  void Window(uint32_t index, uint32_t old, uint32_t value) {
    Event("cwnd", flows[index].id, old, -1, value);
  }
  void Threshold(uint32_t index, uint32_t old, uint32_t value) {
    Event("ssthresh", flows[index].id, old, -1, value);
  }
  void TcpTx(uint32_t index, Ptr<const Packet> p, const TcpHeader& header, Ptr<const TcpSocketBase>) {
    if (!p->GetSize()) return;
    auto& f = flows[index];
    uint32_t seq = header.GetSequenceNumber().GetValue();
    f.txSegments++;
    if (seq < f.highSequence) { f.retransmissions++; Event("tcp_retransmit", f.id, seq, -1, p->GetSize()); }
    f.highSequence = std::max(f.highSequence, seq+p->GetSize());
  }
  void ModulateJitter(uint32_t linkIdx) {
    auto& l = links[linkIdx];
    double extra = l.jitterMedian * std::exp(std::normal_distribution<double>(0.0, l.jitterSigma)(l.jitterRng));
    if (extra > 0.25) extra = 0.25;
    double target = l.delay + extra;
    double applied = l.appliedDelay > 0.0 ? std::max(target, l.appliedDelay - l.jitterStep * 0.9) : target;
    l.jitterOffset = applied - l.delay;
    l.appliedDelay = applied;
    if (l.active) {
      l.dev[0]->GetChannel()->SetAttribute("Delay", TimeValue(Seconds(applied)));
    }
    if (Now() + l.jitterStep < duration) {
      Simulator::Schedule(Seconds(l.jitterStep), &Engine::ModulateJitter, this, linkIdx);
    }
  }
  void EmitStateBlock(const std::string& tag) {
    std::cout << tag << ' ' << std::setprecision(17) << Now() << ' ' << links.size()*2 << '\n';
    for (uint32_t i=0; i<links.size(); ++i)
      for (uint32_t d=0; d<2; ++d) {
        std::cout << i << ' ' << d << ' ' << links[i].dev[d]->GetQueue()->GetNPackets()
                  << ' ' << links[i].dev[d]->GetQueue()->GetNBytes();
        if(qos) {
          auto queue=DynamicCast<ClassQueue>(links[i].dev[d]->GetQueue());
          for(uint32_t c=0;c<3;++c) std::cout << ' ' << queue->ClassPackets(c) << ' ' << queue->ClassBytes(c);
          for(uint32_t c=0;c<3;++c) std::cout << ' ' << queue->arrived[c] << ' ' << queue->served[c] << ' ' << queue->rejected[c];
        }
        std::cout << '\n';
      }
    if (telemetryV2) {
      std::cout << "LINKS " << links.size() << '\n';
      for (uint32_t i=0; i<links.size(); ++i) {
        const auto& l = links[i];
        std::cout << i << ' ' << (l.active ? 1 : 0) << ' ' << l.delay << ' ' << l.appliedDelay << '\n';
      }
      std::cout << "FLOWS " << flows.size() << '\n';
      double now = Now();
      for (const auto& f : flows) {
        uint64_t inFlight = f.udpGenerated - f.udpDelivered - f.udpDropped;
        uint64_t pendingNotDue = inFlight > f.overdueInFlight ? (inFlight - f.overdueInFlight) : 0;
        bool isActive = (f.start <= now && now < f.end) && (f.protocol == "tcp" || f.rate > 0);
        std::cout << f.id << ' ' << f.serviceClass << ' ' << (isActive ? 1 : 0) << ' '
                  << f.udpGenerated << ' ' << f.udpDelivered << ' ' << f.udpDropped << ' '
                  << inFlight << ' ' << f.udpDeliveredBytes << ' '
                  << f.onTime << ' ' << f.late << ' ' << f.deadlineDropped << ' '
                  << f.deadlineExpired << ' ' << f.overdueInFlight << ' ' << pendingNotDue << ' '
                  << f.accepted << ' ' << f.received << ' ' << f.retransmissions << '\n';
      }
    }
    std::cout << "END\n" << std::flush;
  }
  void SetupUdp(uint32_t index) {
    auto& flow = flows[index];
    auto receiver = Socket::CreateSocket(nodes.Get(flow.dst), UdpSocketFactory::GetTypeId());
    if (receiver->Bind(InetSocketAddress(identities[flow.dst], 9000 + index)) == -1)
      throw std::runtime_error("UDP receiver Bind failed");
    receivers.push_back(receiver);
    receiver->SetRecvCallback(MakeCallback(&Engine::ReceiveUdp, this).Bind(index));
    flow.socket = Socket::CreateSocket(nodes.Get(flow.src), UdpSocketFactory::GetTypeId());
    if (flow.socket->Bind(InetSocketAddress(identities[flow.src], 0)) == -1)
      throw std::runtime_error("UDP sender Bind failed");
  }

  void InjectUdp(uint32_t count) {
    if (!telemetryV2 || !classRouting || count > 56000 - flows.size())
      throw std::runtime_error("Invalid message batch");
    for (uint32_t i = 0; i < count; ++i) {
      Flow message{};
      if (!(std::cin >> message.id >> message.src >> message.dst >> message.serviceClass)
          || message.src >= nodes.GetN() || message.dst >= nodes.GetN()
          || message.src == message.dst || message.serviceClass > 2 || flowIndexById.count(message.id))
        throw std::runtime_error("Invalid message");
      message.protocol = "udp";
      message.size = 256;
      message.start = Now();
      message.end = duration;
      message.rate = 2048 / (duration + 1);
      message.deadlineNs = message.serviceClass == 0 ? 75000000 :
                           message.serviceClass == 1 ? 100000000 : -1;
      uint32_t index = flows.size();
      flows.push_back(message);
      flowIndexById[message.id] = index;
      SetupUdp(index);
      // Execute after Update returns and all of the new class routes are installed.
      Simulator::ScheduleNow(&Engine::SendUdp, this, index);
    }
  }

  void Update(uint32_t index) {
    auto& snap = snapshots[index];
    std::map<std::pair<uint32_t,uint32_t>, std::pair<uint32_t,int>> activeAdj;
    for (uint32_t i=0; i<links.size(); ++i) {
      auto& l = links[i];
      bool up = snap.links.count(i);
      bool wasUp = l.active;
      if (l.active && !up) {
        l.active = false;
        for (uint32_t dir=0; dir<2; ++dir) {
          l.dev[dir]->GetQueue()->Flush();
          for (auto& [uid, p] : l.flying[dir]) {
            l.error[1-dir]->invalid.insert(uid);
            Finish(p, "link_down_in_flight");
          }
        }
      }
      if (wasUp != up || index == 0) Event("link", i, l.a, l.b, up);
      l.active = up;
      for (uint32_t dir=0; dir<2; ++dir) {
        l.error[dir]->active = up;
        auto ip = nodes.Get(dir ? l.b : l.a)->GetObject<Ipv4>();
        if (up) ip->SetUp(l.interface[dir]); else ip->SetDown(l.interface[dir]);
      }
      if (up) {
        l.delay = snap.links.at(i);
        double applied = l.delay + l.jitterOffset;
        if (l.appliedDelay > 0.0 && l.jitterMedian > 0.0) {
          applied = std::max(applied, l.appliedDelay - l.jitterStep * 0.9);
        }
        l.appliedDelay = applied;
        l.dev[0]->GetChannel()->SetAttribute("Delay", TimeValue(Seconds(applied)));
        activeAdj[{l.a, l.b}] = {i, 0};
        activeAdj[{l.b, l.a}] = {i, 1};
      } else {
        l.delay = 0.0;
        l.appliedDelay = 0.0;
      }
    }
    events.flush();
    // Synchronous control handshake while ns-3 is paused inside this event.
    EmitStateBlock("STATE");
    std::string word;
    uint32_t count;
    if (!(std::cin >> word >> count)) throw std::runtime_error("Missing route response");
    if (word == "INJECT") {
      InjectUdp(count);
      if (!(std::cin >> word >> count)) throw std::runtime_error("Missing route response after injection");
    }
    while (word == "SPLITS" || word == "SCHEDULER") {
      if (word == "SPLITS") {
        flowSplits.clear();
        for (uint32_t i=0; i<count; ++i) {
          uint32_t fid; double ratio;
          if (!(std::cin >> fid >> ratio) || !flowIndexById.count(fid) || !std::isfinite(ratio) || ratio < 0 || ratio > 1)
            throw std::runtime_error("Invalid flow split allocation");
          flowSplits[fid] = ratio;
        }
      } else {
        for (uint32_t c=0; c<3; ++c)
          if (!(std::cin >> dynamicWeights[c]) || dynamicWeights[c] < 1 || dynamicWeights[c] > 1000)
            throw std::runtime_error("Invalid dynamic scheduler weight");
        for (auto& link : links) for (auto device : link.dev) {
          auto queue = DynamicCast<ClassQueue>(device->GetQueue());
          if (queue) queue->SetScheduling(dynamicWeights, quantum);
        }
      }
      if (!(std::cin >> word >> count)) throw std::runtime_error("Missing route response after resource action");
    }
    if (word != "ROUTES") throw std::runtime_error("Missing route response");
    for (auto route : routes) {
      while(route->GetNRoutes()) route->RemoveRoute(0);
      if(classRouting) for(auto table : route->classes) while(table->GetNRoutes()) table->RemoveRoute(0);
      for (auto& [key, table] : route->flowVariants) while(table->GetNRoutes()) table->RemoveRoute(0);
    }
    std::map<std::tuple<uint32_t,uint32_t,uint32_t>,uint32_t> updated;
    std::map<std::tuple<uint32_t,uint8_t,uint32_t,uint32_t>,uint32_t> updatedFlow;
    for (uint32_t i=0; i<count; ++i) {
      uint32_t c=2, src, dst, next;
      if(classRouting && !(std::cin >> c)) throw std::runtime_error("Invalid route class");
      if (!(std::cin >> src >> dst >> next)) throw std::runtime_error("Truncated route response");
      if (src>=nodes.GetN() || dst>=nodes.GetN() || next>=nodes.GetN() || src==dst)
        throw std::runtime_error("Invalid routing endpoint");
      auto it = activeAdj.find({src, next});
      if (it == activeAdj.end()) throw std::runtime_error("Route selects an unavailable link");
      const auto& l = links[it->second.first];
      int dir = it->second.second;
      Ptr<Ipv4StaticRouting> table = routes[src];
      bool flowSpecific = classRouting && c >= 3;
      uint32_t flowId = 0;
      uint8_t variant = 0;
      if (flowSpecific) {
        const uint32_t encoded = c - 3;
        flowId = encoded / 2;
        variant = encoded % 2;
        if (!flowIndexById.count(flowId)) throw std::runtime_error("Unknown per-flow route identity");
        table = routes[src]->GetFlowVariant(flowId, variant);
      } else if (classRouting) {
        if (c > 2) throw std::runtime_error("Invalid route class");
        table = routes[src]->classes[c];
      }
      table->AddHostRouteTo(identities[dst], l.address[1-dir], l.interface[dir]);
      if (flowSpecific) {
        if (!updatedFlow.emplace(std::make_tuple(flowId,variant,src,dst),next).second) throw std::runtime_error("Duplicate per-flow route");
      } else if (!updated.emplace(std::make_tuple(c,src,dst),next).second) throw std::runtime_error("Duplicate route");
    }
    for (auto& [key,next] : updated)
      if (!nextHops.count(key) || nextHops[key]!=next) Event(classRouting ? "class_route" : "route", std::get<1>(key), std::get<2>(key), next, 1, classRouting ? std::to_string(std::get<0>(key)) : "-");
    for (auto& [key,next] : nextHops)
      if (!updated.count(key)) Event(classRouting ? "class_route" : "route", std::get<1>(key), std::get<2>(key), -1, 0, classRouting ? std::to_string(std::get<0>(key)) : "-");
    nextHops = std::move(updated);
    flowNextHops = std::move(updatedFlow);
  }

  void Load(const std::string& input, const std::string& output) {
    std::ifstream in(input);
    uint32_t n, m, f, k, seed;
    std::string magic;
    in >> magic >> n >> m >> f >> k >> duration >> seed >> mtu >> ttl >> qos
       >> weights[0] >> weights[1] >> weights[2] >> quantum >> classRouting;
    if ((magic!="LEO4" && magic!="LEO5" && magic!="LEO5E" && magic!="LEO6") || !in) throw std::runtime_error("Invalid plan header");
    const bool hasChannelEffects = (magic == "LEO5" || magic == "LEO5E" || magic == "LEO6");
    telemetryV2 = (magic == "LEO6");
    if (magic == "LEO6" || magic == "LEO5E") {
      in >> schedulerMode;
    }
    RngSeedManager::SetSeed(seed);
    Config::SetDefault("ns3::Ipv4L3Protocol::DefaultTtl", UintegerValue(ttl));
    Config::SetDefault("ns3::TcpL4Protocol::SocketType", TypeIdValue(TcpLinuxReno::GetTypeId()));
    Config::SetDefault("ns3::TcpSocketBase::Sack", BooleanValue(false));
    events.open(output+"/events.tsv"); udp.open(output+"/udp.tsv"); tcp.open(output+"/tcp.tsv");
    if (!events || !udp || !tcp) throw std::runtime_error("Cannot open result files");
    events << std::setprecision(17); udp << std::setprecision(17); tcp << std::setprecision(17);
    events << "time_s\tkind\titem\ta\tb\tvalue\tdetail\n";
    udp << "packet_id\tflow_id\tsize_bytes\troute_variant\tcreated_s\tstatus\tended_s\treason\tpath\n";
    tcp << "flow_id\taccepted_bytes\tdelivered_bytes\tdata_tx_segments\tretransmissions\n";
    nodes.Create(n);
    InternetStackHelper stack;
    Ipv4StaticRoutingHelper routing;
    stack.SetRoutingHelper(routing); stack.Install(nodes);
    for (uint32_t i=0; i<n; ++i) {
      auto ip = nodes.Get(i)->GetObject<Ipv4>();
      Ipv4Address identity(0xac100001 + i);
      identities.push_back(identity);
      ip->AddAddress(0, Ipv4InterfaceAddress(identity, Ipv4Mask("255.255.255.255")));
      auto stableRouting = CreateObject<IdentityRouting>();
      stableRouting->identity = identity;
      stableRouting->perClass = classRouting;
      ip->SetRoutingProtocol(stableRouting);
      routes.push_back(stableRouting);
      auto l3 = nodes.Get(i)->GetObject<Ipv4L3Protocol>();
      l3->TraceConnectWithoutContext("Drop", MakeCallback(&Engine::IpDrop, this));
      l3->TraceConnectWithoutContext("UnicastForward", MakeCallback(&Engine::Forward, this).Bind(i));
    }
    links.resize(m);
    for (uint32_t i=0; i<m; ++i) {
      auto& l = links[i]; in >> l.a >> l.b >> l.rate >> l.queue;
      if (hasChannelEffects) {
        in >> l.lossRate[0] >> l.lossRate[1] >> l.jitterMedian >> l.jitterSigma >> l.jitterStep;
      }
      l.jitterRng.seed((uint64_t(seed) << 32) ^ (i * 0x9e3779b97f4a7c15ULL + 1ULL));
      PointToPointHelper helper; helper.DisableFlowControl();
      helper.SetDeviceAttribute("DataRate", DataRateValue(DataRate(l.rate)));
      helper.SetDeviceAttribute("Mtu", UintegerValue(mtu));
      helper.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(ns3::QueueSize(std::to_string(l.queue)+"p")));
      auto devices = helper.Install(nodes.Get(l.a), nodes.Get(l.b));
      Ipv4AddressHelper address;
      address.SetBase(Ipv4Address(0x0a000000+i*4), Ipv4Mask("255.255.255.252"));
      auto interfaces = address.Assign(devices);
      for (uint32_t d=0; d<2; ++d) {
        l.dev[d] = DynamicCast<PointToPointNetDevice>(devices.Get(d));
        if(qos) {
          auto queue=CreateObject<ClassQueue>();
          queue->Configure(l.queue,weights,quantum,schedulerMode);
          queue->changed=[this,i,d](uint32_t c,uint32_t count) { Event("class_queue",i,d,c,count); };
          l.dev[d]->SetQueue(queue);
        }
        l.interface[d] = nodes.Get(d?l.b:l.a)->GetObject<Ipv4>()->GetInterfaceForDevice(l.dev[d]);
        l.address[d] = interfaces.GetAddress(d);
        l.error[d] = CreateObject<LinkError>();
        l.error[d]->lossRate = l.lossRate[1-d];
        l.error[d]->rng.seed((uint64_t(seed) << 32) ^ ((uint64_t(i) * 2 + d) * 0xbf58476d1ce4e5b9ULL + 7ULL));
        l.dev[d]->SetReceiveErrorModel(l.error[d]);
        l.dev[d]->GetQueue()->TraceConnectWithoutContext("Drop", MakeCallback(&Engine::QueueDrop,this).Bind(i,d));
        l.dev[d]->GetQueue()->TraceConnectWithoutContext("PacketsInQueue", MakeCallback(&Engine::QueueSize,this).Bind(i,d));
        l.dev[d]->TraceConnectWithoutContext("PhyTxBegin", MakeCallback(&Engine::TxBegin,this).Bind(i,d));
        l.dev[d]->TraceConnectWithoutContext("PhyRxEnd", MakeCallback(&Engine::RxEnd,this).Bind(i,d));
        l.dev[d]->TraceConnectWithoutContext("PhyRxDrop", MakeCallback(&Engine::RxDrop,this).Bind(i,d));
      }
      if (hasChannelEffects && l.jitterMedian > 0.0 && l.jitterStep > 0.0) {
        Simulator::Schedule(Seconds(0), &Engine::ModulateJitter, this, i);
      }
    }
    flows.resize(f);
    for (uint32_t i=0; i<f; ++i) {
      auto& flow = flows[i];
      in >> flow.id >> flow.src >> flow.dst >> flow.protocol >> flow.start >> flow.end >> flow.rate >> flow.size >> flow.maxBytes >> flow.serviceClass;
      if (telemetryV2) {
        in >> flow.deadlineNs;
      }
      flowIndexById[flow.id] = i;
    }
    snapshots.resize(k);
    for (auto& snap : snapshots) {
      uint32_t count; in >> snap.time >> count;
      for (uint32_t i=0; i<count; ++i) { uint32_t link; double delay; in >> link >> delay; snap.links[link]=delay; }
    }
    if (!in) throw std::runtime_error("Truncated scenario plan");
    // All topology/control events are registered before traffic events.
    for (uint32_t i=0; i<k; ++i) Simulator::Schedule(Seconds(snapshots[i].time), &Engine::Update, this, i);
    for (uint32_t i=0; i<f; ++i) {
      auto& flow = flows[i];
      if (flow.protocol=="udp") {
        SetupUdp(i);
        if (flow.rate>0) Simulator::Schedule(Seconds(flow.start), &Engine::SendUdp,this,i);
      } else {
        PacketSinkHelper sink("ns3::TcpSocketFactory",InetSocketAddress(identities[flow.dst],9000+i));
        auto apps = sink.Install(nodes.Get(flow.dst)); apps.Start(Seconds(0));
        apps.Get(0)->TraceConnectWithoutContext("Rx",MakeCallback(&Engine::ReceiveTcp,this).Bind(i));
        flow.socket = Socket::CreateSocket(nodes.Get(flow.src),TcpSocketFactory::GetTypeId());
        flow.socket->SetAttribute("SegmentSize",UintegerValue(flow.size));
        if (flow.socket->Bind(InetSocketAddress(identities[flow.src],0)) == -1) throw std::runtime_error("TCP sender Bind failed");
        flow.socket->SetConnectCallback(MakeCallback(&Engine::TcpConnected,this).Bind(i),MakeCallback(&Engine::TcpFailed,this).Bind(i));
        flow.socket->SetSendCallback(MakeCallback(&Engine::TcpWritable,this).Bind(i));
        flow.socket->TraceConnectWithoutContext("CongestionWindow",MakeCallback(&Engine::Window,this).Bind(i));
        flow.socket->TraceConnectWithoutContext("SlowStartThreshold",MakeCallback(&Engine::Threshold,this).Bind(i));
        flow.socket->TraceConnectWithoutContext("Tx",MakeCallback(&Engine::TcpTx,this).Bind(i));
        Simulator::Schedule(Seconds(flow.start),&Engine::StartTcp,this,i);
      }
    }
  }
  void Run() {
    Simulator::Stop(Seconds(duration)); Simulator::Run();
    for (auto& [id,r] : packets) {
      udp << id << '\t' << r.flow << '\t' << r.size << '\t' << unsigned(r.routeVariant) << '\t'
          << r.created << '\t' << r.status << '\t'
          << (r.ended<0?duration:r.ended) << '\t' << r.reason << '\t';
      for (size_t i=0;i<r.path.size();++i) { if(i) udp << ','; udp << r.path[i]; }
      udp << '\n';
    }
    for (auto& f : flows) if(f.protocol=="tcp")
      tcp << f.id << '\t' << f.accepted << '\t' << f.received << '\t' << f.txSegments << '\t' << f.retransmissions << '\n';
    events.flush(); udp.flush(); tcp.flush();
    if (telemetryV2) {
      EmitStateBlock("TERMINAL");
    }
    Simulator::Destroy(); std::cout << "DONE\n" << std::flush;
  }
};

void CheckReno() {
  auto reno = CreateObject<TcpLinuxReno>(); auto state = CreateObject<TcpSocketState>();
  state->m_segmentSize=1000; state->m_cWnd=10000; state->m_ssThresh=20000;
  reno->IncreaseWindow(state,1); uint32_t slow=state->m_cWnd;
  state->m_cWnd=10000;
  uint32_t half=reno->GetSsThresh(state,10000);
  state->m_cWnd=20000; state->m_ssThresh=10000; state->m_isCwndLimited=true;
  for(int i=0;i<20;++i) reno->IncreaseWindow(state,1);
  std::cout << slow << ' ' << half << ' ' << state->m_cWnd << '\n';
  if(slow!=11000 || half!=5000 || state->m_cWnd!=21000) throw std::runtime_error("Reno arithmetic check failed");
}
}
int main(int argc,char** argv) {
  try {
    if(argc==2 && std::string(argv[1])=="--check-reno") { leo::CheckReno(); return 0; }
    if(argc!=3) throw std::runtime_error("Usage: engine PLAN OUTPUT_DIRECTORY");
    leo::Engine engine; engine.Load(argv[1],argv[2]); engine.Run(); return 0;
  } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
