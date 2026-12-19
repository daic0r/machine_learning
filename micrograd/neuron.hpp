#ifndef NEURON_HPP
#define NEURON_HPP

#include <algorithm>
#include <functional>
#include <vector>
#include <random>
#include <ranges>
#include <span>
#include <type_traits>
#include "value.hpp"

namespace ice {
   class neuron {

      std::vector<value> m_weights;
      value m_bias{};

      static double dice() {
         static std::random_device dev{};
         static std::mt19937 rnd{dev()};
         static std::uniform_real_distribution<> dist(-1.0, 1.0);

         return dist(rnd);
      }

   public:
      neuron(std::size_t nin)
         : m_weights{ 
            std::invoke([nin] {
               auto ret = std::vector<value>{};
               ret.reserve(nin);
               std::ranges::generate_n(std::back_inserter(ret), nin, dice);
               return ret;
            })
         },
         m_bias{dice()}
      {
      }

      value operator()(std::span<const value> x) const {
         assert(x.size() == m_weights.size());

         const auto acc = std::ranges::fold_left(std::views::zip(m_weights, x), value{m_bias}, [](const value& acc, const auto& wx) {
            return acc + (std::get<0>(wx) * std::get<1>(wx));
         });
         
         return acc.tanh();
      }

      std::span<const value> weights() const noexcept {
         return m_weights;
      }
      const value& bias() const noexcept {
         return m_bias;
      }

      auto parameters() const noexcept {
         return std::views::concat(m_weights, std::views::single(m_bias));
      }

   }; // neuron

   
   class layer {
      std::vector<neuron> m_neurons;

   public:

      layer(std::size_t nin, std::size_t nout)
         : m_neurons{
            std::invoke([nin, nout]() {
               return std::views::iota(0UZ, nout)
                  | std::views::transform([nin]([[maybe_unused]] auto i) { return neuron{nin}; })
                  | std::ranges::to<std::vector>();
                  })
         }
      {
      }

      std::vector<value> operator()(std::span<const value> x) const {
         return m_neurons

            | std::views::transform([&x](const neuron& n) {
               return n(x);
            })
            | std::ranges::to<std::vector>();
      }

      std::span<const neuron> neurons() const noexcept {
         return m_neurons;
      }

      auto parameters() const noexcept {
         return m_neurons
            | std::views::transform([](const neuron& n) { return n.parameters(); })
            | std::views::join;
      }

   }; // layer


   class MLP {
      std::vector<layer> m_layers;

   public:
      // nouts = array of sizes with the number of neurons in each layer
      MLP(std::size_t nin, std::span<const std::size_t> nouts) 
         : m_layers {
            std::invoke([nin, &nouts]() {
               return std::views::concat(std::views::single(nin), nouts)
               | std::views::slide(2)
               | std::views::transform([](auto&& rng) {
                  static_assert(std::is_rvalue_reference_v<decltype(rng)>);

                  auto it = rng.begin();
                  const auto nin = *it++;
                  const auto nout = *it;
                  return layer{ nin, nout };
               })
               | std::ranges::to<std::vector>();
            })
         }
      {
      }

      std::vector<value> operator()(std::span<const value> x) {
         std::vector<value> tmp{ x.begin(), x.end() };
         for (const auto& layer : m_layers) {
            tmp = layer(tmp);
         }
         return tmp;
      }

      std::span<const layer> layers() const noexcept {
         return m_layers;
      }

      auto parameters() const noexcept {
         return m_layers
            | std::views::transform([](const layer& l) { return l. parameters(); })
            | std::views::join;
      }
   };
}

#endif
