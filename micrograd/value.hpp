#ifndef VALUE_HPP
#define VALUE_HPP

#include <cassert>
#include <cmath>
#include <functional>
#include <print>
#include <memory>
#include <unordered_set>
#include <ranges>

namespace ice {
   using backward_func_t = std::function<void()>;

   class value { 

      enum Operation {
         NONE,
         ADD,
         MUL,
         TANH,
         POW
      };

      struct sNode {
         double m_value{};
         double m_gradient{};
         Operation m_prev_op{};
         backward_func_t m_backward{};
         std::vector<std::shared_ptr<sNode>> m_inputs{};
      };

      std::shared_ptr<sNode> m_data{}; 

   public:
      value(double val = 0.0, Operation prev_op = NONE,
            std::vector<std::shared_ptr<sNode>> inputs = {})
         : m_data{std::make_shared<sNode>( 
               val,
               0.0,
               prev_op,
               []{},
               inputs
            )}
      {}
      value(const value&) = default;
      value& operator=(const value&) = default;
      value(value&&) = default;
      value& operator=(value&&) = default;
      ~value() = default;

      double get_value() const noexcept {
         return m_data->m_value;
      }
      double get_gradient() const noexcept {
         return m_data->m_gradient;
      }

      void descend(double rate) const {
         m_data->m_value -= rate * m_data->m_gradient;
      }

      value operator+(const value& rhs) const {
         auto ret = value{ 
            m_data->m_value + rhs.m_data->m_value, 
            ADD, 
            { this->m_data, rhs.m_data } 
         };
         ret.m_data->m_backward = [data=ret.m_data.get()]{ 
            assert(data->m_inputs.size() == 2);
            data->m_inputs[0]->m_gradient += 1.0 * data->m_gradient;
            data->m_inputs[1]->m_gradient += 1.0 * data->m_gradient;
         };

         return ret;
      }

      value operator-(const value& rhs) const {
         return *this + (rhs * -1.0);
      }

      value operator*(const value& rhs) const {
         auto ret = value{ 
            m_data->m_value * rhs.m_data->m_value, 
            MUL, 
            { this->m_data, rhs.m_data }
         };
         ret.m_data->m_backward = [data=ret.m_data.get()]{ 
            assert(data->m_inputs.size() == 2);
            data->m_inputs[0]->m_gradient += data->m_inputs[1]->m_value * data->m_gradient;
            data->m_inputs[1]->m_gradient += data->m_inputs[0]->m_value * data->m_gradient;
         };

         return ret;
      }

      value operator/(const value& rhs) const {
         return *this * rhs.pow(-1.0);
      }

      value tanh() const {
         auto ret = value{ std::tanh(m_data->m_value), TANH, { this->m_data } };
         ret.m_data->m_backward = [data=ret.m_data.get()]{
            assert(data->m_inputs.size() == 1);
            data->m_inputs[0]->m_gradient += (1.0 - data->m_value*data->m_value) * data->m_gradient;
         };

         return ret;
      }

      value pow(double exp) const {
         auto ret = value{ std::pow(m_data->m_value, exp), POW, { this->m_data } };
         ret.m_data->m_backward = [data=ret.m_data.get(), exp]{
            assert(data->m_inputs.size() == 1);
            data->m_inputs[0]->m_gradient += (exp * std::pow(data->m_inputs[0]->m_value, exp - 1.0)) * data->m_gradient;
         };

         return ret;
      }

      void backpropagate() {
         std::vector<sNode*> deps;
         std::unordered_set<sNode*> visited;

         const auto topo_sort = [this, &deps, &visited](this auto&& self, sNode* node) -> void {
            if (!visited.contains(node)) {
               visited.insert(node);
               for (const auto child : node->m_inputs 
                     | std::views::transform([](const std::shared_ptr<sNode>& n)
                        { return n.get(); }))
               {
                  self(child);
               }
               if (node != m_data.get())
                  node->m_gradient = 0.0;
               deps.push_back(node);
            }
         };

         m_data->m_gradient = 1.0;
         topo_sort(m_data.get());

         for (const auto node : deps | std::views::reverse) {
            node->m_backward();
         }
      }

   };
}


#endif
