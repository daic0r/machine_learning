.PHONY: clean

micrograd: main.cpp value.hpp neuron.hpp
	clang++ -std=c++26 -Wall -Wextra -Wpedantic -fsanitize=undefined,address -g -o micrograd main.cpp

clean:
	rm micrograd
