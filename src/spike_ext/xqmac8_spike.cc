#include "decode_macros.h"
#include "disasm.h"
#include "extension.h"
#include "processor.h"
#include "mmu.h"
#include "trap.h"

#include <cstdint>

static constexpr uint32_t xqmac8_match =
    (0x2bU << 25) | (0x0U << 12) | 0x0bU;
static constexpr uint32_t xqmac8_mask =
    (0x7fU << 25) | (0x7U << 12) | 0x7fU;

static constexpr uint32_t xrequant_match =
    (0x2bU << 25) | (0x1U << 12) | 0x0bU;
static constexpr uint32_t xrequant_mask =
    (0x7fU << 25) | (0x7U << 12) | 0x7fU;

// X7 accumulator file (docs/EXT_XACC.md): sixteen 32-bit accumulators inside the xqmac unit.
//   xqmacc a, rs1, rs2 (funct3 = 2): acc[a] += 8-lane dot product; a is the rd field (0-15), no register write.
//   xqmrd  rd, a      (funct3 = 3): rd = sext(acc[a]); acc[a] = 0; a is the rs1 field (0-15), rs2 must be x0.
static constexpr uint32_t xqmacc_match = (0x2bU << 25) | (0x2U << 12) | 0x0bU;
static constexpr uint32_t xqmacc_mask = (0x7fU << 25) | (0x7U << 12) | 0x7fU;
static constexpr uint32_t xqmrd_match = (0x2bU << 25) | (0x3U << 12) | 0x0bU;
static constexpr uint32_t xqmrd_mask = (0x7fU << 25) | (0x1fU << 20) | (0x7U << 12) | 0x7fU;
static uint32_t xacc[16];

// ldpi (custom-1, I-type, funct3 = 3): rs1 += sext(imm12); rd = mem64[rs1] (pre-increment). See docs/EXT_POSTINC.md.
static constexpr uint32_t ldpi_match = (0x3U << 12) | 0x2bU;
static constexpr uint32_t ldpi_mask = (0x7U << 12) | 0x7fU;

struct xreg_arg_t : public arg_t {
    explicit xreg_arg_t(int which) : which(which) {}
    std::string to_string(insn_t insn) const override
    {
        switch (which) {
        case 0: return xpr_name[insn.rd()];
        case 1: return xpr_name[insn.rs1()];
        default: return xpr_name[insn.rs2()];
        }
    }
    int which;
};

struct ldpi_arg_t : public arg_t {
    std::string to_string(insn_t insn) const override
    {
        return std::to_string(insn.i_imm()) + "(" + xpr_name[insn.rs1()] + ")";
    }
};

struct acc_arg_t : public arg_t {
    explicit acc_arg_t(bool in_rs1) : in_rs1(in_rs1) {}
    std::string to_string(insn_t insn) const override
    {
        return "acc" + std::to_string(in_rs1 ? insn.rs1() : insn.rd());
    }
    bool in_rs1;
};
static acc_arg_t x_acc_rd(false);
static acc_arg_t x_acc_rs1(true);

static xreg_arg_t x_rd(0);
static xreg_arg_t x_rs1(1);
static xreg_arg_t x_rs2(2);
static ldpi_arg_t x_ldpi;

static reg_t xqmac8_execute(processor_t* processor, insn_t insn, reg_t pc)
{
    state_t* state = processor->get_state();
    reg_t packed_a = state->XPR[insn.rs1()];
    reg_t packed_b = state->XPR[insn.rs2()];
    // rd is written only: the instruction returns the 8-lane dot product, software accumulates.
    int64_t result = 0;

    for (int lane = 0; lane < 8; ++lane) {
        int shift = lane * 8;
        int8_t a = static_cast<int8_t>(packed_a >> shift);
        int8_t b = static_cast<int8_t>(packed_b >> shift);
        result += static_cast<int64_t>(a) * static_cast<int64_t>(b);
    }

    if (insn.rd() != 0) {
        state->XPR.write(insn.rd(), static_cast<reg_t>(result));
    }
    return pc + 4;
}

static reg_t xqmacc_execute(processor_t* processor, insn_t insn, reg_t pc)
{
    state_t* state = processor->get_state();
    if (insn.rd() >= 16) {
        throw trap_illegal_instruction(insn.bits());
    }
    reg_t packed_a = state->XPR[insn.rs1()];
    reg_t packed_b = state->XPR[insn.rs2()];
    int32_t dot = 0;
    for (int lane = 0; lane < 8; ++lane) {
        dot += static_cast<int8_t>(packed_a >> (8 * lane)) * static_cast<int8_t>(packed_b >> (8 * lane));
    }
    xacc[insn.rd()] += static_cast<uint32_t>(dot);   // wraps modulo 2^32 like the hardware adder
    return pc + 4;
}

static reg_t xqmrd_execute(processor_t* processor, insn_t insn, reg_t pc)
{
    state_t* state = processor->get_state();
    if (insn.rs1() >= 16) {
        throw trap_illegal_instruction(insn.bits());
    }
    int32_t value = static_cast<int32_t>(xacc[insn.rs1()]);
    xacc[insn.rs1()] = 0;
    if (insn.rd() != 0) {
        state->XPR.write(insn.rd(), static_cast<reg_t>(static_cast<int64_t>(value)));
    }
    return pc + 4;
}

static reg_t xrequant_execute(processor_t* processor, insn_t insn, reg_t pc)
{
    state_t* state = processor->get_state();
    // rd is written only. rs1 = accumulator, rs2 = packed {mode, shift, zero point, multiplier}.
    reg_t packed = state->XPR[insn.rs2()];
    int32_t multiplier = static_cast<int32_t>(static_cast<uint32_t>(packed));
    int32_t zero_point = static_cast<int8_t>(packed >> 32);
    int shift_field = static_cast<int8_t>(packed >> 40);
    bool half_away = ((packed >> 49) & 1) != 0;
    int32_t accumulator = static_cast<int32_t>(state->XPR[insn.rs1()]);

    // The shift field is TFLite's signed shift, clamped to -31..31 (> 0 shifts the accumulator
    // left first). Rounding: mode bit 49 = 0 half-up (FC/CONV), 1 half-away (BMM, ADD/MUL).
    // No operand value traps. Semantics are defined in src/kernels/xrequant_ref.h.
    if (shift_field > 31) {
        shift_field = 31;
    } else if (shift_field < -31) {
        shift_field = -31;
    }
    int left = shift_field > 0 ? shift_field : 0;
    int shift = shift_field > 0 ? 0 : -shift_field;
    accumulator = static_cast<int32_t>(static_cast<uint32_t>(accumulator) << left);
    int64_t product;
    int64_t v;
    if (accumulator == INT32_MIN && multiplier == INT32_MIN) {
        v = INT32_MAX;
    } else {
        int64_t ab = static_cast<int64_t>(accumulator) * static_cast<int64_t>(multiplier);
        int64_t n = ab + (ab >= 0 ? (static_cast<int64_t>(1) << 30)
                                  : (1 - (static_cast<int64_t>(1) << 30)));
        v = n >= 0 ? (n >> 31) : -((-n) >> 31);
    }
    if (shift == 0) {
        product = v;
    } else if (!half_away) {
        product = (v + (static_cast<int64_t>(1) << (shift - 1))) >> shift;
    } else {
        int64_t mask = (static_cast<int64_t>(1) << shift) - 1;
        int64_t rem = v & mask;
        int64_t thr = (mask >> 1) + (v < 0 ? 1 : 0);
        product = (v >> shift) + (rem > thr ? 1 : 0);
    }    product += zero_point;
    if (product > 127) {
        product = 127;
    } else if (product < -128) {
        product = -128;
    }

    if (insn.rd() != 0) {
        state->XPR.write(insn.rd(), static_cast<reg_t>(static_cast<int8_t>(product)));
    }
    return pc + 4;
}

// The load happens first: if it traps (misaligned, access fault) rs1 is not modified.
// rd == rs1 or rd == x0 is reserved and raises an illegal-instruction trap.
static reg_t ldpi_execute(processor_t* processor, insn_t insn, reg_t pc)
{
    state_t* state = processor->get_state();
    if (insn.rd() == 0 || insn.rd() == insn.rs1()) {
        throw trap_illegal_instruction(insn.bits());
    }
    reg_t addr = state->XPR[insn.rs1()] + static_cast<reg_t>(insn.i_imm());
    int64_t value = processor->get_mmu()->load<int64_t>(addr);
    state->XPR.write(insn.rd(), static_cast<reg_t>(value));
    state->XPR.write(insn.rs1(), addr);
    return pc + 4;
}

struct xqmac8_extension_t : public extension_t {
    const char* name() const override { return "xqmac8"; }

    std::vector<insn_desc_t> get_instructions(const processor_t&) override
    {
        return {
            {xqmac8_match, xqmac8_mask, xqmac8_execute, xqmac8_execute,
             xqmac8_execute, xqmac8_execute, xqmac8_execute, xqmac8_execute,
             xqmac8_execute, xqmac8_execute},
            {xrequant_match, xrequant_mask, xrequant_execute, xrequant_execute,
             xrequant_execute, xrequant_execute, xrequant_execute,
             xrequant_execute,              xrequant_execute, xrequant_execute},
            {ldpi_match, ldpi_mask, ldpi_execute, ldpi_execute, ldpi_execute,
             ldpi_execute, ldpi_execute, ldpi_execute, ldpi_execute, ldpi_execute},
            {xqmacc_match, xqmacc_mask, xqmacc_execute, xqmacc_execute, xqmacc_execute,
             xqmacc_execute, xqmacc_execute, xqmacc_execute, xqmacc_execute, xqmacc_execute},
            {xqmrd_match, xqmrd_mask, xqmrd_execute, xqmrd_execute, xqmrd_execute,
             xqmrd_execute, xqmrd_execute, xqmrd_execute, xqmrd_execute, xqmrd_execute},
        };
    }

    std::vector<disasm_insn_t*> get_disasms(const processor_t*) override
    {
        return {
            new disasm_insn_t("xqmac8", xqmac8_match, xqmac8_mask,
                              {&x_rd, &x_rs1, &x_rs2}),
            new disasm_insn_t("xrequant", xrequant_match, xrequant_mask,
                              {&x_rd, &x_rs1, &x_rs2}),
            new disasm_insn_t("ldpi", ldpi_match, ldpi_mask, {&x_rd, &x_ldpi}),
            new disasm_insn_t("xqmacc", xqmacc_match, xqmacc_mask, {&x_acc_rd, &x_rs1, &x_rs2}),
            new disasm_insn_t("xqmrd", xqmrd_match, xqmrd_mask, {&x_rd, &x_acc_rs1}),
        };
    }
};

REGISTER_EXTENSION(xqmac8, []() {
    static xqmac8_extension_t extension;
    return &extension;
})
