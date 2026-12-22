// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "reorder_onednn.hpp"
#include "reorder_inst.h"
#include "impls/onednn/utils.hpp"
#include "primitive_onednn_base.h"
#include "registry/implementation_manager.hpp"

#include <oneapi/dnnl/dnnl.hpp>

#include <memory>

namespace cldnn {
namespace onednn {

namespace {

struct reorder_memory_descs {
    dnnl::memory::desc input;
    dnnl::memory::desc output;
};

bool is_reorder_weights(const kernel_impl_params& impl_params) {
    return format::is_weights_format(impl_params.get_input_layout().format) ||
           format::is_weights_format(impl_params.get_output_layout().format);
}

reorder_memory_descs get_reorder_memory_descs(const kernel_impl_params& impl_params) {
    if (!is_reorder_weights(impl_params)) {
        auto input_md = onednn::layout_to_memory_desc_blocked(impl_params.get_input_layout(0), dnnl::memory::format_tag::undef);
        auto output_md = onednn::layout_to_memory_desc_blocked(impl_params.get_output_layout(), dnnl::memory::format_tag::undef);

        OPENVINO_ASSERT(input_md.get_format_kind() != dnnl::memory::format_kind::any,
                        "[GPU] The format kind of the input memory descriptor of onednn reorder cannot be 'any'.");
        OPENVINO_ASSERT(output_md.get_format_kind() != dnnl::memory::format_kind::any,
                        "[GPU] The format kind of the output memory descriptor of onednn reorder cannot be 'any'.");

        return {input_md, output_md};
    }

    const auto& prim = impl_params.typed_desc<reorder>();
    const auto& weights_params = prim->weights_reorder_params;
    OPENVINO_ASSERT(weights_params != nullptr, "[GPU] Reorder weights parameters are missing.");
    OPENVINO_ASSERT(impl_params.get_input_layout().bytes_count() == weights_params->get_input_layout().bytes_count(),
                    "[GPU] Input layout doesn't match required reorder weights layout");

    // Weight-cache imports must reuse the serialized oneDNN descriptors: reconstructing them
    // from logical layouts loses the custom format selected when the primitive was compiled.
    if (auto onednn_weights_params = std::dynamic_pointer_cast<WeightsReorderParamsOneDNN>(weights_params)) {
        return {*onednn_weights_params->_in_desc, *onednn_weights_params->_out_desc};
    }

    return {onednn::layout_to_memory_desc(weights_params->get_input_layout()),
            onednn::layout_to_memory_desc(weights_params->get_output_layout())};
}

}  // namespace

struct reorder_onednn : typed_primitive_onednn_impl<reorder, dnnl::reorder::primitive_desc, dnnl::reorder> {
    using parent = typed_primitive_onednn_impl<reorder, dnnl::reorder::primitive_desc, dnnl::reorder>;
    using parent::parent;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::onednn::reorder_onednn)

protected:
    std::unique_ptr<primitive_impl> clone() const override {
        return std::make_unique<reorder_onednn>(*this);
    }

    std::unordered_map<int, dnnl::memory> get_arguments(reorder_inst& instance) const override {
        std::unordered_map<int, dnnl::memory> args;

        int input_idx = DNNL_ARG_FROM;
        for (size_t i = 0; i < instance.inputs_memory_count(); i++) {
            auto& input = instance.input_memory(i);
            auto offset = onednn::get_offset(instance.get_input_layout(i),
                                             _pd.dnnl::primitive_desc_base::src_desc(static_cast<int>(i)));
            args.insert({input_idx++, input.get_onednn_memory(_pd.dnnl::primitive_desc_base::src_desc(static_cast<int>(i)), offset)});
        }

        {
            auto& output = instance.output_memory();
            auto offset = onednn::get_offset(instance.get_output_layout(), _pd.dnnl::primitive_desc_base::dst_desc(0));
            args.insert({DNNL_ARG_DST, output.get_onednn_memory(_pd.dnnl::primitive_desc_base::dst_desc(0), offset)});
        }

        return args;
    }

    static std::shared_ptr<dnnl::reorder::primitive_desc> get_reorder_primitive_descriptor(const kernel_impl_params& impl_params,
                                                                                           const dnnl::primitive_attr& attr) {
        auto& engine = impl_params.prog->get_engine();
        const auto [input_md, output_md] = get_reorder_memory_descs(impl_params);

        return std::make_shared<dnnl::reorder::primitive_desc>(
            engine.get_onednn_engine(),
            input_md,
            engine.get_onednn_engine(),
            output_md,
            attr);
    }

public:
    void save(BinaryOutputBuffer& ob) const override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        parent::save(ob);

        ob << get_cache_blob();
#endif
    }

    void load(BinaryInputBuffer& ib) override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        parent::load(ib);

        const kernel_impl_params* impl_params = reinterpret_cast<kernel_impl_params*>(ib.getKernelImplParams());
        const auto [input_md, output_md] = get_reorder_memory_descs(*impl_params);

        auto prim_desc = std::make_shared<dnnl::reorder::primitive_desc>(
            ib.get_engine().get_onednn_engine(),
            input_md,
            ib.get_engine().get_onednn_engine(),
            output_md,
            *_attrs.get());
        _pd = *prim_desc;

        std::vector<uint8_t> prim_cache;
        ib >> prim_cache;

        _scratchpad_md = _pd.scratchpad_desc();
        _prim = make_primitive_from_blob(prim_cache);
#endif
    }

    static std::unique_ptr<primitive_impl> create(const reorder_node& arg, const kernel_impl_params& impl_params) {
        if (is_reorder_weights(impl_params)) {
            return create_reorder_weights(impl_params);
        }
        auto& engine = impl_params.prog->get_engine();
        const auto& config = impl_params.prog->get_config();
        auto attr = impl_params.attrs_onednn;
        auto prim_desc = get_reorder_primitive_descriptor(impl_params, *attr);
        return std::make_unique<reorder_onednn>(engine, config, attr, *prim_desc);
    }

    static std::unique_ptr<primitive_impl> create_reorder_weights(const kernel_impl_params& impl_param) {
        auto& engine = impl_param.prog->get_engine();
        const auto [input_md, output_md] = get_reorder_memory_descs(impl_param);

        auto attr = std::make_shared<dnnl::primitive_attr>();
        auto reorder_prim = std::make_shared<dnnl::reorder::primitive_desc>(
            engine.get_onednn_engine(),
            input_md,
            engine.get_onednn_engine(),
            output_md,
            *attr);

        return std::make_unique<reorder_onednn>(engine, impl_param.prog->get_config(), attr, *reorder_prim);
    }
};

std::unique_ptr<primitive_impl> ReorderImplementationManager::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<reorder>());
    return onednn::reorder_onednn::create(static_cast<const reorder_node&>(node), params);
}

std::unique_ptr<primitive_impl> ReorderImplementationManager::create_impl(const kernel_impl_params& params) const {
    OPENVINO_ASSERT(is_reorder_weights(params));

    return onednn::reorder_onednn::create_reorder_weights(params);
}

}  // namespace onednn
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::onednn::reorder_onednn)
