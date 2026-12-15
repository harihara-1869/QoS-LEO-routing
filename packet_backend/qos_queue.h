#pragma once
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include <algorithm>
#include <array>
#include <deque>
#include <functional>
#include <limits>

namespace leo {
using namespace ns3;

class ServiceClass : public Tag {
public:
  uint8_t value = 2; // CONTROL=0, REALTIME=1, BULK=2
  static TypeId GetTypeId() {
    static TypeId tid = TypeId("leo::ServiceClass").SetParent<Tag>().AddConstructor<ServiceClass>();
    return tid;
  }
  TypeId GetInstanceTypeId() const override { return GetTypeId(); }
  uint32_t GetSerializedSize() const override { return 1; }
  void Serialize(TagBuffer b) const override { b.WriteU8(value); }
  void Deserialize(TagBuffer b) override { value = b.ReadU8(); }
  void Print(std::ostream& out) const override { out << unsigned(value); }
};
inline uint32_t ClassOf(Ptr<const Packet> packet) {
  ServiceClass tag;
  return packet->PeekPacketTag(tag) ? tag.value : 2; // TCP bulk, including ACKs
}

class AbsoluteDeadline : public Tag {
public:
  uint64_t value = UINT64_MAX;
  static TypeId GetTypeId() {
    static TypeId tid = TypeId("leo::AbsoluteDeadline").SetParent<Tag>().AddConstructor<AbsoluteDeadline>();
    return tid;
  }
  TypeId GetInstanceTypeId() const override { return GetTypeId(); }
  uint32_t GetSerializedSize() const override { return 8; }
  void Serialize(TagBuffer b) const override { b.WriteU64(value); }
  void Deserialize(TagBuffer b) override { value = b.ReadU64(); }
  void Print(std::ostream& out) const override { out << value; }
};

class FlowIdentity : public Tag {
public:
  uint32_t value = 0;
  static TypeId GetTypeId() {
    static TypeId tid = TypeId("leo::FlowIdentity").SetParent<Tag>().AddConstructor<FlowIdentity>();
    return tid;
  }
  TypeId GetInstanceTypeId() const override { return GetTypeId(); }
  uint32_t GetSerializedSize() const override { return 4; }
  void Serialize(TagBuffer b) const override { b.WriteU32(value); }
  void Deserialize(TagBuffer b) override { value = b.ReadU32(); }
  void Print(std::ostream& out) const override { out << value; }
};

class FlowRouteVariant : public Tag {
public:
  uint8_t value = 0;
  static TypeId GetTypeId() {
    static TypeId tid = TypeId("leo::FlowRouteVariant").SetParent<Tag>().AddConstructor<FlowRouteVariant>();
    return tid;
  }
  TypeId GetInstanceTypeId() const override { return GetTypeId(); }
  uint32_t GetSerializedSize() const override { return 1; }
  void Serialize(TagBuffer b) const override { b.WriteU8(value); }
  void Deserialize(TagBuffer b) override { value = b.ReadU8(); }
  void Print(std::ostream& out) const override { out << unsigned(value); }
};

// Work-conserving byte deficit round robin; separate admission reservations
// prevent a flood in one class from taking all another class's queue slots.
class ClassQueue : public Queue<Packet> {
public:
  static TypeId GetTypeId() {
    static TypeId tid = TypeId("leo::ClassQueue").SetParent<Queue<Packet>>().AddConstructor<ClassQueue>();
    return tid;
  }
  std::function<void(uint32_t, uint32_t)> changed;
  std::array<uint64_t,3> arrived{0,0,0}, served{0,0,0}, rejected{0,0,0};
  void Configure(uint32_t total, const std::array<uint32_t,3>& weights, uint32_t baseQuantum, uint32_t mode = 0) {
    SetMaxSize(QueueSize(std::to_string(total)+"p"));
    limit = {total/3,total/3,total-2*(total/3)};
    for (uint32_t c=0;c<3;++c) { quantum[c] = uint64_t(baseQuantum)*weights[c]; schedulingWeight[c] = weights[c]; }
    schedulerMode = mode;
    bulkGuardBytes = uint64_t(baseQuantum) * 3;
    bulkUrgentBytes = 0;
  }
  void SetScheduling(const std::array<uint32_t,3>& weights, uint32_t baseQuantum) {
    for (uint32_t c=0;c<3;++c) { quantum[c] = uint64_t(baseQuantum)*weights[c]; schedulingWeight[c] = weights[c]; }
    // Direct-control policies use a hybrid mode: deadline slack only breaks
    // ties for packets close to expiry; weighted DRR remains the fallback.
    schedulerMode = 5;
  }
  uint32_t ClassPackets(uint32_t c) const { return heads[c].size(); }
  uint32_t ClassBytes(uint32_t c) const { return bytes[c]; }
  bool Enqueue(Ptr<Packet> packet) override {
    uint32_t c = ClassOf(packet);
    if (c>=3) { DropBeforeEnqueue(packet); return false; }
    arrived[c]+=packet->GetSize();
    if (heads[c].size()>=limit[c]) { rejected[c]+=packet->GetSize(); DropBeforeEnqueue(packet); return false; }
    Iterator inserted;
    if (!DoEnqueue(GetContainer().end(),packet,inserted)) { rejected[c]+=packet->GetSize(); return false; }
    heads[c].push_back(inserted); bytes[c]+=packet->GetSize();
    Notify(c);
    return true;
  }
  Ptr<Packet> Dequeue() override { return Take(false); }
  Ptr<Packet> Remove() override { return Take(true); }
  Ptr<const Packet> Peek() const override {
    auto d = deficit; auto c = cursor; bool visit = newVisit;
    int selected = Select(d,c,visit);
    return selected<0 ? nullptr : DoPeek(heads[selected].front());
  }
private:
  std::array<std::deque<ConstIterator>,3> heads;
  std::array<uint32_t,3> limit{1,1,1}, bytes{0,0,0};
  std::array<uint64_t,3> deficit{0,0,0}, quantum{6000,3000,1500};
  std::array<uint32_t,3> schedulingWeight{4,2,1};
  uint32_t cursor=0;
  bool newVisit=true;
  uint32_t schedulerMode=0;
  uint64_t bulkGuardBytes=4500, bulkUrgentBytes=0;
  void Notify(uint32_t c) { if(changed) changed(c,heads[c].size()); }
  int Select(std::array<uint64_t,3>& d, uint32_t& c, bool& visit) const {
    if (IsEmpty()) return -1;
    if (schedulerMode == 1) {
      if (!heads[2].empty() && bulkUrgentBytes >= bulkGuardBytes) return 2;
      if (!heads[0].empty()) return 0;
      if (!heads[1].empty()) return 1;
      return 2;
    }
    if (schedulerMode == 2) {
      if (!heads[2].empty() && bulkUrgentBytes >= bulkGuardBytes) return 2;
      int selected = -1;
      uint64_t earliest = UINT64_MAX;
      for (uint32_t cls = 0; cls < 2; ++cls) {
        if (heads[cls].empty()) continue;
        AbsoluteDeadline deadline;
        uint64_t value = (*heads[cls].front())->PeekPacketTag(deadline) ? deadline.value : UINT64_MAX;
        if (selected < 0 || value < earliest || (value == earliest && cls < uint32_t(selected))) {
          selected = int(cls);
          earliest = value;
        }
      }
      if (selected >= 0) return selected;
      return heads[2].empty() ? -1 : 2;
    }
    if (schedulerMode == 4) {
      if (!heads[2].empty() && bulkUrgentBytes >= bulkGuardBytes) return 2;
      int selected = -1;
      double best = std::numeric_limits<double>::infinity();
      const uint64_t now = Simulator::Now().GetNanoSeconds();
      for (uint32_t cls = 0; cls < 2; ++cls) {
        if (heads[cls].empty()) continue;
        AbsoluteDeadline deadline;
        const uint64_t due = (*heads[cls].front())->PeekPacketTag(deadline) ? deadline.value : UINT64_MAX;
        const double slack = due == UINT64_MAX ? std::numeric_limits<double>::infinity() :
                             double(due > now ? due-now : 0);
        // A datagram whose deadline has already passed is no longer feasible;
        // serving it ahead of a still-feasible packet wastes scarce urgent
        // service. Keep it queued behind any feasible urgent head.
        const double weightedSlack = (slack <= 0.0 ? 1e30 :
            slack / std::max<uint32_t>(schedulingWeight[cls], 1));
        if (selected < 0 || weightedSlack < best || (weightedSlack == best && cls < uint32_t(selected))) {
          selected = int(cls); best = weightedSlack;
        }
      }
      if (selected >= 0) return selected;
      return heads[2].empty() ? -1 : 2;
    }
    if (schedulerMode == 5) {
      if (!heads[2].empty() && bulkUrgentBytes >= bulkGuardBytes) return 2;
      int selected = -1;
      double best = std::numeric_limits<double>::infinity();
      const uint64_t now = Simulator::Now().GetNanoSeconds();
      constexpr uint64_t urgentWindowNs = 20000000; // 20 ms bounded slack override
      for (uint32_t cls = 0; cls < 2; ++cls) {
        if (heads[cls].empty()) continue;
        AbsoluteDeadline deadline;
        if (!(*heads[cls].front())->PeekPacketTag(deadline) || deadline.value <= now) continue;
        const uint64_t slack = deadline.value-now;
        if (slack > urgentWindowNs) continue;
        const double weightedSlack = double(slack) /
            std::max<uint32_t>(schedulingWeight[cls], 1);
        if (selected < 0 || weightedSlack < best ||
            (weightedSlack == best && cls < uint32_t(selected))) {
          selected = int(cls); best = weightedSlack;
        }
      }
      if (selected >= 0) return selected;
    }
    if ((schedulerMode == 3 || schedulerMode == 5) &&
        !heads[2].empty() && bulkUrgentBytes >= bulkGuardBytes) return 2;
    for (;;) {
      if (heads[c].empty()) d[c]=0;
      else {
        if (visit) d[c]+=quantum[c];
        visit=false;
        if ((*heads[c].front())->GetSize()<=d[c]) {
          d[c]-=(*heads[c].front())->GetSize();
          return c;
        }
      }
      c=(c+1)%3; visit=true;
    }
  }
  Ptr<Packet> Take(bool drop) {
    int c=Select(deficit,cursor,newVisit);
    if(c<0) return nullptr;
    auto position=heads[c].front(); heads[c].pop_front();
    uint32_t pktSize = (*position)->GetSize();
    bytes[c]-=pktSize;
    if(!drop) served[c]+=pktSize;
    if((schedulerMode == 1 || schedulerMode == 2 || schedulerMode == 3 || schedulerMode == 4 || schedulerMode == 5) && !drop) {
      if (c == 2 || heads[2].empty()) bulkUrgentBytes = 0;
      else bulkUrgentBytes += pktSize;
    }
    auto packet=drop ? DoRemove(position) : DoDequeue(position);
    Notify(c);
    if(heads[c].empty()) { deficit[c]=0; cursor=(c+1)%3; newVisit=true; }
    if(IsEmpty()) { deficit={0,0,0}; cursor=0; newVisit=true; bulkUrgentBytes=0; }
    return packet;
  }
};
}
