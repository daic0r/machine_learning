#ifndef FORMATTERS_HPP
#define FORMATTERS_HPP

template <>
struct std::formatter<ice::neuron> : std::formatter<double> {
    template <typename FormatContext>
    auto format(const ice::neuron& n, FormatContext& ctx) const {
        using base = std::formatter<double>;

        ctx.advance_to(std::format_to(ctx.out(), "neuron(weights=["));

        bool first = true;
        for (const auto& w : n.weights()) {
            if (!first) {
                ctx.advance_to(std::format_to(ctx.out(), ", "));
            }
            first = false;
            ctx.advance_to(base::format(w.get_value(), ctx));
        }

        ctx.advance_to(std::format_to(ctx.out(), "], bias="));
        ctx.advance_to(base::format(n.bias().get_value(), ctx));
        return std::format_to(ctx.out(), ")");
    }
};

template <>
struct std::formatter<ice::value> : std::formatter<double> {
    template <typename FormatContext>
    auto format(const ice::value& v, FormatContext& ctx) const {
        using base = std::formatter<double>;

        ctx.advance_to(std::format_to(ctx.out(), "value(data="));
        ctx.advance_to(base::format(v.get_value(), ctx));
        ctx.advance_to(std::format_to(ctx.out(), ", grad="));
        ctx.advance_to(base::format(v.get_gradient(), ctx));
        return std::format_to(ctx.out(), ")");
    }
};

#endif

