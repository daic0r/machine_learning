#include <print>
#include "value.hpp"
#include "neuron.hpp"
#include "formatters.hpp"

int main() {
   using namespace ice;

   MLP n{3, { 4, 4, 1 }};
   std::array<value, 3> x{2.0, 3.0, -1.0};
   const auto outs = n(x);
   std::println("{}", outs);

   /*
   auto x1 = value{2.0};
   auto x2 = value{0.0};
   auto w1 = value{-3.0};
   auto w2 = value{1.0};
   auto b = value{6.8813735870195432};
   auto x1w1 = x1*w1;
   auto x2w2 = x2*w2;
   auto x1w1x2w2 = x1w1 + x2w2;
   auto n = x1w1x2w2 + b;
   auto o = n.tanh();
   o.backpropagate();

   // Print all the values and gradients nicely formatted

   std::println("x1: value = {}, gradient = {}", x1.get_value(), x1.get_gradient());
   std::println("x2: value = {}, gradient = {}", x2.get_value(), x2.get_gradient());
   std::println("w1: value = {}, gradient = {}", w1.get_value(), w1.get_gradient());
   std::println("w2: value = {}, gradient = {}", w2.get_value(), w2.get_gradient());
   std::println("b: value = {}, gradient = {}", b.get_value(), b.get_gradient());
   std::println("x1w1: value = {}, gradient = {}", x1w1.get_value(), x1w1.get_gradient());
   std::println("x2w2: value = {}, gradient = {}", x2w2.get_value(), x2w2.get_gradient());
   std::println("x1w1x2w2: value = {}, gradient = {}", x1w1x2w2.get_value(), x1w1x2w2.get_gradient());
   std::println("n: value = {}, gradient = {}", n.get_value(), n.get_gradient());
   std::println("o: value = {}, gradient = {}", o.get_value(), o.get_gradient());
   */


   /*
   auto u = value{ 3.0 };
   auto v = u + u;
   v.backpropagate();
   std::println("u: value = {}, gradient = {}", u.get_value(), u.get_gradient());

   auto a = value{-2.0};
   auto b = value{3.0};
   auto d = a * b;
   auto e = a + b;
   auto f = d * e;
   f.backpropagate();

   std::println("a: value = {}, gradient = {}", a.get_value(), a.get_gradient()); 
   std::println("b: value = {}, gradient = {}", b.get_value(), b.get_gradient());
   std::println("d: value = {}, gradient = {}", d.get_value(), d.get_gradient());
   std::println("e: value = {}, gradient = {}", e.get_value(), e.get_gradient());
   std::println("f: value = {}, gradient = {}", f.get_value(), f.get_gradient());
   */
   
}
