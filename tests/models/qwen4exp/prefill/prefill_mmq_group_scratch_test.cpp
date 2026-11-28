// prefill_mmq_group_scratch_test - the group-scratch run splitting against hand-built routing distributions, with
// no device. `mmq_split_runs` is the whole of what prepare_products does before the bounds array goes to the GPU:
// it splits a group's experts into consecutive runs of at most the scratch cap - one expert never split - and gives
// each run a relative bounds table, exactly where the down product reads it back from. The checks are the ones the
// device side assumes: runs cover the group's experts in order, no expert split, rows and max_rows exact, every
// table cumulative from its run's first row, rel pointing at it in the array as the device sees it, and the whole
// (base + tables) staying inside the bounds_ints budget.
#include "models/qwen4exp/prefill/layout.hpp"

#include <cstdio>
#include <vector>

namespace {

using basalt::prefill::detail::MmqRun;
using basalt::prefill::detail::MMQ_GROUP;
using basalt::prefill::detail::mmq_split_runs;

// Layer bounds and counts from the experts' rows, in launch order: bounds[j] the expert's first row, bounds[n] the
// layer's total - exactly what prepare_products hands to the splitter.
struct Routing {
    std::vector<int32_t> bounds, counts;
    explicit Routing(const std::vector<int32_t>& rows) : counts(rows) {
        bounds.assign(rows.size() + 1, 0);
        for (size_t i = 0; i < rows.size(); ++i) bounds[i + 1] = bounds[i] + rows[i];
    }
};

// Split [first, end) and report whether the run's relative table sits at rel and reads as the device side reads it:
// cumulative from the run's first row, ending at the run's rows.
bool table_ok(const MmqRun& r, const Routing& rt, size_t base, const std::vector<int32_t>& tables) {
    if ((size_t) r.rel < base) return false;
    const size_t at = (size_t) r.rel - base;
    const size_t k = (size_t) (r.j1 - r.j0);
    if (at + k + 1 > tables.size()) return false;
    for (size_t i = 0; i <= k; ++i)
        if (tables[at + i] != rt.bounds[(size_t) r.j0 + i] - r.row0) return false;
    return tables[at + k] == r.rows;
}

}  // namespace

int main() {
    int failures = 0;
    auto check = [&](const char* name, bool ok) {
        std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) ++failures;
    };

    // A group that fits under the cap: one run, table the group's cumulative bounds, rel at the base.
    {
        const Routing rt({3, 5, 8});
        std::vector<MmqRun> runs; std::vector<int32_t> tables;
        mmq_split_runs(rt.bounds.data(), rt.counts.data(), 0, rt.counts.size(), 100, 1000, runs, tables);
        check("fits: one run", runs.size() == 1 && runs[0].j0 == 0 && runs[0].j1 == 3 &&
              runs[0].row0 == 0 && runs[0].rows == 16 && runs[0].max_rows == 8);
        check("fits: table", runs.size() == 1 && runs[0].rel == 1000 && tables.size() == 4 &&
              tables[0] == 0 && tables[1] == 3 && tables[2] == 8 && tables[3] == 16);
    }

    // Skewed routing: the first expert takes the cap past, so the split lands after it; the run keeps its rows even
    // though the lone expert is over the cap - one expert is never split.
    {
        const Routing rt({100, 40, 40, 20});
        std::vector<MmqRun> runs; std::vector<int32_t> tables;
        mmq_split_runs(rt.bounds.data(), rt.counts.data(), 0, rt.counts.size(), 128, 7, runs, tables);
        check("skew: two runs", runs.size() == 2);
        check("skew: lone over-cap expert kept",
              runs.size() == 2 && runs[0].j0 == 0 && runs[0].j1 == 1 && runs[0].rows == 100 && runs[0].max_rows == 100);
        check("skew: rest in run two",
              runs.size() == 2 && runs[1].j0 == 1 && runs[1].j1 == 4 && runs[1].row0 == 100 &&
              runs[1].rows == 100 && runs[1].max_rows == 40);
        check("skew: tables", runs.size() == 2 && table_ok(runs[0], rt, 7, tables) && table_ok(runs[1], rt, 7, tables));
    }

    // A run of exactly the cap is not split: the next expert past it is what breaks the run (strictly over).
    {
        const Routing rt({64, 64});
        std::vector<MmqRun> runs; std::vector<int32_t> tables;
        mmq_split_runs(rt.bounds.data(), rt.counts.data(), 0, rt.counts.size(), 128, 0, runs, tables);
        check("cap boundary: rows == cap stays one run",
              runs.size() == 1 && runs[0].j1 == 2 && runs[0].rows == 128);
    }

    // A run's max_rows is its largest expert wherever it sits, not its first or last.
    {
        const Routing rt({5, 42, 9});
        std::vector<MmqRun> runs; std::vector<int32_t> tables;
        mmq_split_runs(rt.bounds.data(), rt.counts.data(), 0, rt.counts.size(), 64, 0, runs, tables);
        check("max_rows: middle expert", runs.size() == 1 && runs[0].max_rows == 42);
    }

    // A group of experts with no rows at all: one empty run, table all zeros - the launch the group gets anyway.
    {
        const Routing rt({0, 0, 0});
        std::vector<MmqRun> runs; std::vector<int32_t> tables;
        mmq_split_runs(rt.bounds.data(), rt.counts.data(), 0, rt.counts.size(), 64, 5, runs, tables);
        check("empty: one run, zero rows", runs.size() == 1 && runs[0].rows == 0 && runs[0].max_rows == 0);
        check("empty: zero table", runs.size() == 1 && table_ok(runs[0], rt, 5, tables));
    }

    // Two groups through one bounds array, as a layer's full set of groups runs: the second group splits at its own
    // first expert (indices and row0 absolute), rel continues with the accumulated tables, and the runs cover every
    // expert of both groups in order, each expert exactly once.
    {
        std::vector<int32_t> rows(20);
        for (size_t j = 0; j < rows.size(); ++j) rows[j] = (int32_t) ((j * 37 + 11) % 53);
        rows[16] = 400;   // the last group's first expert is the heavy one
        const Routing rt(rows);
        const size_t base = rt.counts.size() + 1 + 2 * (MMQ_GROUP + 1);
        std::vector<MmqRun> runs; std::vector<int32_t> tables;
        mmq_split_runs(rt.bounds.data(), rt.counts.data(), 0, MMQ_GROUP, 128, base, runs, tables);
        mmq_split_runs(rt.bounds.data(), rt.counts.data(), MMQ_GROUP, rt.counts.size(), 128, base, runs, tables);
        bool covers = true, tables_ok = true;
        size_t next = 0;
        for (const MmqRun& r : runs) {
            if (r.j0 != (int) next) covers = false;
            next = (size_t) r.j1;
            tables_ok = tables_ok && table_ok(r, rt, base, tables);
        }
        check("groups: experts covered in order", covers && next == rt.counts.size());
        check("groups: rel and tables continue", tables_ok);
        check("groups: heavy last group split", runs.size() >= 3);
        // Every run of more than one expert is at most the cap; a lone expert may exceed it.
        bool fits = true;
        for (const MmqRun& r : runs)
            if (r.j1 > r.j0 + 1 && (size_t) r.rows > 128) fits = false;
        check("groups: multi-expert runs under the cap", fits);
    }

    // The array the device receives - base plus every table - inside the bounds_ints budget, at the pack's largest
    // expert count and worst case: every expert alone in its own run.
    {
        for (const int64_t ne : {16ll, 512ll}) {
            const size_t n = (size_t) ne, ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
            const size_t base = n + 1 + ng * (MMQ_GROUP + 1);
            const size_t worst_tables = 2 * n;   // n runs of one expert, table two entries
            const size_t budget = 2 * (size_t) (ne + ne / MMQ_GROUP + 2) + 3 * (size_t) ne + 64;
            check("budget: worst case fits bounds_ints", base + worst_tables <= budget);
        }
    }

    return failures == 0 ? 0 : 1;
}
