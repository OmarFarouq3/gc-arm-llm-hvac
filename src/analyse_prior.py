"""Dev-set check of the learned prior (report/preregistration.md part B). No LLM call.

1. Leave-one-fault-out AUC of the prior on the dev sample (seed 42), per fault file.
   The LLM's own ranking (share of paper_rag runs that flag the rule) is shown next to it.
2. Variant (b) "filter": dev metrics of paper_rag's cached dev answers with anomaly
   answers dropped below each threshold; the threshold is chosen by the pre-registered
   rule (learned_prior.choose_threshold), then compared with paper_rag (paired bootstrap,
   pre-registered verdict). NOTE: this is in-sample (threshold chosen on the same rules),
   so it is optimistic; it only serves the variant choice.
3. Variant (a) "context": prints example prompts (--examples N). Its dev check needs an
   LLM run: python -m src.run_experiment --arms paper_rag prior_context

Outputs: results/tables/prior_auc_dev.csv, prior_threshold_dev.csv, prior_filter_dev.csv.

Run: python -m src.analyse_prior [--examples 2]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src import learned_prior as lp
from src import run_experiment as rx


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--examples", type=int, default=0, help="print N example prompts of variant (a)")
    args = p.parse_args(argv)
    pd.set_option("display.width", 200)

    s, specs = rx.settings(), rx.load_specs()
    rules = rx.evaluation_set(s, specs)
    y = [r["label"] for r in rules]
    prior = rx.rule_priors(rules, s, specs)
    tables = rx.TABLES

    # 1. AUC per file, next to the LLM's own ranking
    auc = lp.auc_by_file(rules, prior)
    plan = rx.plan_arm("paper_rag", rules, s, specs)
    if plan["status"] != "cached":
        raise SystemExit(f"llm_paper_rag.csv is {plan['status']} (fingerprint {plan['fingerprint']}): "
                         "the dev answers of paper_rag are needed")
    src = pd.read_csv(plan["path"])
    runs = rx.predictions_by_run(src, len(rules))
    flag_share = np.mean([[int(p > 0) for p in run] for run in runs], axis=0)
    auc["llm_paper_rag_auc"] = lp.auc_by_file(rules, flag_share)["auc"]
    auc.to_csv(tables / "prior_auc_dev.csv", index=False)
    print("\nLeave-one-fault-out AUC of the learned prior on the dev sample (anomaly vs normal)")
    print(auc.round(3).to_string(index=False))

    # 2. Variant (b)
    table = lp.threshold_table(y, runs, prior)
    table.to_csv(tables / "prior_threshold_dev.csv", index=False)
    t = lp.choose_threshold(table)
    print("\nVariant (b) filter on paper_rag's dev answers (mean over 3 runs; t = 0 is paper_rag)")
    print(table.round(4).to_string(index=False))
    print(f"pre-registered choice: threshold {t} (highest dev macro-F1, ties -> smaller)")
    filt = rx.filter_arm(src, prior, t, plan["fingerprint"])
    runs_f = rx.predictions_by_run(filt, len(rules))
    sig = rx.significance_table({"paper_rag": runs, "prior_filter": runs_f}, y, s["seed"])
    sig.to_csv(tables / "prior_filter_dev.csv", index=False)
    print("\n(in-sample: the threshold was chosen on these rules)")
    print(rx.format_verdict(rx.prereg_verdict(sig, "prior_filter")))

    # 3. Variant (a) example prompts
    if args.examples:
        from src import llm_diagnose as llm
        arm = rx.ARMS["prior_context"]
        extra = rx.make_extra_lines(arm, s, specs)
        picks = [int(np.argmax(prior)), int(np.argmin(prior))][: args.examples]
        for i in picks:
            r = rules[i]
            pr = rx._prompt_rules([r])[0]
            msgs = llm.build_prompts([pr], True, lambda _: extra(r))[0][0]
            print(f"\n=== example: dev rule {i} (prior {prior[i]:.3f}) ===")
            for m in msgs:
                print(f"--- {m['role'].upper()} ---\n{m['content']}")


if __name__ == "__main__":
    main()
