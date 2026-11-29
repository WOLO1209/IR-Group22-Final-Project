#include <algorithm>
#include <chrono>
#include <string>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gz/common/Console.hh>

#include <gz/msgs/stringmsg.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/transport/Node.hh>
#include <gz/math/Color.hh>
#include <gz/math/Temperature.hh>
#include <gz/sim/System.hh>
#include <gz/sim/EntityComponentManager.hh>
#include <gz/sim/components/Material.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/ParentEntity.hh>
#include <gz/sim/components/Temperature.hh>
#include <gz/sim/components/Visibility.hh>
#include <sdf/Material.hh>

namespace warehouse_sim
{
namespace
{
enum class HazardKind { Fire, Box };

struct DiscoveryEvent
{
  std::string name;
  HazardKind kind;
};

struct ScheduledRemoval
{
  std::chrono::steady_clock::duration time;
  HazardKind kind;
};

struct PendingRemovalConfirmation
{
  std::string name;
  HazardKind kind;
};

constexpr auto kRemovalDelay = std::chrono::seconds(10);
constexpr std::size_t kUndiscoveredFireWarningThreshold = 15;
constexpr double kHeatingRateKelvinPerSecond = 2.0;
constexpr double kMaximumTemperatureKelvin = 600.0 + 273.15;
// The visual changes from heat source to visible fire at 250 °C.
constexpr double kIgnitionTemperatureKelvin = 250.0 + 273.15;
constexpr std::uint32_t kFireVisibilityFlags = 0x3u;
}

class HazardHeatManager final : public gz::sim::System,
                                public gz::sim::ISystemConfigure,
                                public gz::sim::ISystemPreUpdate
{
  public: void Configure(const gz::sim::Entity &,
      const std::shared_ptr<const sdf::Element> &,
      gz::sim::EntityComponentManager &,
      gz::sim::EventManager &) override
  {
    this->node.Subscribe("/hazards/discovered",
        &HazardHeatManager::OnFireDiscovered, this);
    this->node.Subscribe("/boxes/discovered",
        &HazardHeatManager::OnBoxDiscovered, this);
  }

  public: void PreUpdate(const gz::sim::UpdateInfo &_info,
      gz::sim::EntityComponentManager &_ecm) override
  {
    if (_info.paused || _info.dt <= std::chrono::steady_clock::duration::zero())
      return;
    const double dt = std::chrono::duration<double>(_info.dt).count();

    // Start the countdown on the simulation thread, using simulation time.
    std::vector<DiscoveryEvent> newDiscoveries;
    {
      std::lock_guard<std::mutex> lock(this->mutex);
      newDiscoveries.swap(this->pendingDiscoveries);
    }
    for (const auto &event : newDiscoveries)
    {
      this->scheduledRemovals.emplace(event.name,
          ScheduledRemoval{_info.simTime + kRemovalDelay, event.kind});
    }

    std::unordered_set<std::string> discoveredSnapshot;
    {
      std::lock_guard<std::mutex> lock(this->mutex);
      discoveredSnapshot = this->discovered;
    }

    std::size_t undiscoveredFires = 0;
    _ecm.Each<gz::sim::components::Name>(
        [&](const gz::sim::Entity &,
            const gz::sim::components::Name *_name)
        {
          const auto &name = _name->Data();
          if (name.rfind("fire_hazard_", 0) == 0 &&
              discoveredSnapshot.count(name) == 0)
          {
            ++undiscoveredFires;
          }
          return true;
        });

    if (undiscoveredFires >= kUndiscoveredFireWarningThreshold)
    {
      if (!this->safeWorkWarningActive)
      {
        gzmsg << "Warning! Temperature of warehouse has exceeded safe working limits!"
              << std::endl;
        this->safeWorkWarningActive = true;
      }
    }
    else
    {
      this->safeWorkWarningActive = false;
    }

    // Gazebo processes RequestRemoveEntity at the end of an update step.
    // Confirm the entity is gone before reporting the completed removal.
    for (auto it = this->removalConfirmations.begin();
         it != this->removalConfirmations.end(); )
    {
      if (_ecm.Component<gz::sim::components::Name>(it->first))
      {
        ++it;
        continue;
      }
      if (it->second.kind == HazardKind::Fire)
        gzmsg << "fire extinguished: " << it->second.name << std::endl;
      else
        gzmsg << "box removed: " << it->second.name << std::endl;
      it = this->removalConfirmations.erase(it);
    }

    for (auto it = this->scheduledRemovals.begin();
         it != this->scheduledRemovals.end(); )
    {
      if (_info.simTime < it->second.time)
      {
        ++it;
        continue;
      }

      gz::sim::Entity modelEntity = gz::sim::kNullEntity;
      const std::string modelName = it->first;
      _ecm.Each<gz::sim::components::Name>(
          [&](const gz::sim::Entity &_entity,
              const gz::sim::components::Name *_name)
          {
            if (_name->Data() == modelName)
            {
              modelEntity = _entity;
              return false;
            }
            return true;
          });

      if (modelEntity == gz::sim::kNullEntity)
      {
        ++it;
        continue;
      }

      _ecm.RequestRemoveEntity(modelEntity);
      this->removalConfirmations.emplace(modelEntity,
          PendingRemovalConfirmation{modelName, it->second.kind});
      it = this->scheduledRemovals.erase(it);
    }

    _ecm.Each<gz::sim::components::Temperature>(
      [&](const gz::sim::Entity &_entity,
          const gz::sim::components::Temperature *_temperature)
      {
        const std::string modelName = this->HazardName(_entity, _ecm);
        if (modelName.empty())
          return true;
        {
          std::lock_guard<std::mutex> lock(this->mutex);
          if (this->discovered.count(modelName))
            return true;
        }

        const double oldK = _temperature->Data().Kelvin();
        const double newK = std::min(
            kMaximumTemperatureKelvin,
            oldK + kHeatingRateKelvinPerSecond * dt);
        if (newK > oldK + 1e-9)
        {
          gz::math::Temperature updated;
          updated.SetKelvin(newK);
          _ecm.SetComponentData<gz::sim::components::Temperature>(_entity, updated);
        }
        if (newK >= kIgnitionTemperatureKelvin)
        {
          this->MakeOrange(_entity, _ecm);
          this->MakeFireVisible(_entity, modelName, _ecm);
        }
        return true;
      });
  }

  private: std::string HazardName(gz::sim::Entity _entity,
      const gz::sim::EntityComponentManager &_ecm) const
  {
    // Temperature belongs to the visual; walk up to its model to get the
    // exact instance name used by the detector's discovery event.
    gz::sim::Entity current = _entity;
    for (int depth = 0; depth < 4 && current != gz::sim::kNullEntity; ++depth)
    {
      const auto *name = _ecm.Component<gz::sim::components::Name>(current);
      if (name && name->Data().rfind("fire_hazard_", 0) == 0)
        return name->Data();
      const auto *parent = _ecm.Component<gz::sim::components::ParentEntity>(current);
      if (!parent)
        break;
      current = parent->Data();
    }
    return {};
  }

  private: void MakeOrange(gz::sim::Entity _entity,
      gz::sim::EntityComponentManager &_ecm)
  {
    if (this->orange.count(_entity))
      return;
    auto *material = _ecm.Component<gz::sim::components::Material>(_entity);
    if (!material)
      return;
    sdf::Material updated = material->Data();
    const gz::math::Color orange(1.0, 0.22, 0.015, 1.0);
    updated.SetAmbient(orange);
    updated.SetDiffuse(orange);
    updated.SetEmissive(gz::math::Color(0.9, 0.12, 0.0, 1.0));
    _ecm.SetComponentData<gz::sim::components::Material>(_entity, updated);
    this->orange.insert(_entity);
  }

  private: void MakeFireVisible(gz::sim::Entity _entity,
      const std::string &_modelName,
      gz::sim::EntityComponentManager &_ecm)
  {
    if (this->fireVisible.count(_entity))
      return;

    // The model starts with flag 0x2 (matched by the thermal camera only).
    // At ignition, add flag 0x1 so the regular camera can render it too.
    auto *visibility = _ecm.Component<gz::sim::components::VisibilityFlags>(_entity);
    if (visibility)
    {
      _ecm.SetComponentData<gz::sim::components::VisibilityFlags>(
          _entity, kFireVisibilityFlags);
    }
    else
    {
      _ecm.CreateComponent(_entity,
          gz::sim::components::VisibilityFlags(kFireVisibilityFlags));
    }
    this->fireVisible.insert(_entity);
    gzmsg << "fire ignited!: " << _modelName << std::endl;
  }

  private: void RegisterDiscovery(const gz::msgs::StringMsg &_msg,
      HazardKind _kind)
  {
    std::lock_guard<std::mutex> lock(this->mutex);
    if (this->discovered.insert(_msg.data()).second)
      this->pendingDiscoveries.push_back({_msg.data(), _kind});
  }

  private: void OnFireDiscovered(const gz::msgs::StringMsg &_msg)
  {
    this->RegisterDiscovery(_msg, HazardKind::Fire);
  }

  private: void OnBoxDiscovered(const gz::msgs::StringMsg &_msg)
  {
    this->RegisterDiscovery(_msg, HazardKind::Box);
  }

  private: gz::transport::Node node;
  private: std::mutex mutex;
  private: std::unordered_set<std::string> discovered;
  private: std::vector<DiscoveryEvent> pendingDiscoveries;
  private: std::unordered_map<std::string, ScheduledRemoval> scheduledRemovals;
  private: std::unordered_map<gz::sim::Entity, PendingRemovalConfirmation> removalConfirmations;
  private: bool safeWorkWarningActive{false};
  private: std::unordered_set<gz::sim::Entity> orange;
  private: std::unordered_set<gz::sim::Entity> fireVisible;
};
}

GZ_ADD_PLUGIN(warehouse_sim::HazardHeatManager,
  gz::sim::System, gz::sim::ISystemConfigure, gz::sim::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(warehouse_sim::HazardHeatManager,
  "warehouse_sim::HazardHeatManager")
