.PHONY: clean

micrograd: main.cpp value.hpp
	clang++ -std=c++23 -Wall -Wextra -Wpedantic -fsanitize=undefined,address -g -o micrograd main.cpp

clean:
	rm micrograd
