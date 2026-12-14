"""Единая точка входа `stylo` (console-script). Подкоманды:

  stylo validate-corpus      — отчёт о качестве корпуса
  stylo clean                — очистка input -> input_clean (NER-маскировка)
  stylo split [--leave-out]  — нарезка на чанки по предложениям
  stylo verify-evaluation-corpus — provenance + cross-work content gate
  stylo warm                 — прогрев DocBin-кеша spaCy
  stylo train                — обучение модели для явно заданной панели кандидатов
  stylo lobo [--model spec]  — честный LOBO одной модели
  stylo sweep [--lobo]       — ablation-sweep «что работает»
  stylo predict              — диагностический рейтинг unknown внутри панели
  stylo fetch-classics       — докачка public-domain классиков
  stylo report               — собрать отчёт
  stylo case run|rank|report|dossier — паспорта исторических кейсов
  stylo verse screen|guard   — проверка на стих и форму сырых текстов (по умолчанию без записи)

Глобально: --config PATH, --set key=value (повторяемо).
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional

from .config import load_config, parse_set_overrides, with_overrides
from .jsonio import dump_strict, dumps_strict
from .models.registry import public_model_help


def _add_global(p: argparse.ArgumentParser):
    p.add_argument("--config", default=None, help="Путь к YAML-конфигу")
    p.add_argument("--set", action="append", default=[], metavar="key=value",
                   help="Переопределить параметр конфига (повторяемо)")


def _cfg(args):
    return load_config(args.config, overrides=parse_set_overrides(args.set))


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(prog="stylo", description="Стилометрия авторства")
    sub = parser.add_subparsers(dest="cmd", required=True)

    simple_commands = {}
    for name in [
        "validate-corpus",
        "clean",
        "verify-evaluation-corpus",
        "warm",
        "train",
        "predict",
        "report",
        "fetch-classics",
        "evaluate",
        "analyze",
    ]:
        sp = sub.add_parser(name)
        _add_global(sp)
        simple_commands[name] = sp
    for name in ("train", "predict", "analyze"):
        simple_commands[name].add_argument(
            "--candidate-author", action="append", default=None,
            help="Author ID in the explicit deployment panel; repeat for each candidate",
        )
    simple_commands["predict"].add_argument(
        "--model-bundle-token",
        required=False,
        help="Trusted content token printed by `stylo train`; required unless pinned in config",
    )
    simple_commands["predict"].add_argument("--target-work", default=None, help="One unknown work as author/work")
    simple_commands["predict"].add_argument("--unknown-dir", default=None, help="Explicit unknown input root for standalone inference")
    simple_commands["report"].add_argument("--target-work", default=None)
    simple_commands["report"].add_argument("--prediction-only", action="store_true")
    simple_commands["report"].add_argument("--result-id", default=None,
        help="Saved result generation ID (or legacy)")
    simple_commands["analyze"].add_argument("--target-work", required=True,
                                           help="Work held out of training, as author/work")
    simple_commands["validate-corpus"].add_argument(
        "--report-only",
        action="store_true",
        help="Write the advisory report but do not fail on severity=error findings",
    )

    sp_split = sub.add_parser("split"); _add_global(sp_split)
    sp_split.add_argument("--leave-out", nargs="*", default=[])

    sp_lobo = sub.add_parser("lobo"); _add_global(sp_lobo)
    sp_lobo.add_argument(
        "--model",
        default="stylo",
        help=public_model_help(),
    )
    sp_lobo.add_argument("--max-books", type=int, default=0)

    sp_sweep = sub.add_parser("sweep"); _add_global(sp_sweep)
    sp_sweep.add_argument("--lobo", action="store_true", help="финал полным LOBO (медленно)")
    sp_sweep.add_argument("--no-baselines", action="store_true")

    sp_case = sub.add_parser("case"); _add_global(sp_case)
    case_sub = sp_case.add_subparsers(dest="case_cmd", required=True)
    sp_case_run = case_sub.add_parser("run")
    sp_case_run.add_argument("spec", help="YAML/JSON case spec")
    sp_case_run.add_argument("--out", default=None, help="Куда записать паспорт JSON")
    sp_case_rank = case_sub.add_parser("rank")
    sp_case_rank.add_argument("paths", nargs="+", help="Case specs или уже готовые passport JSON")
    sp_case_rank.add_argument("--out", default=None, help="Куда записать ранжированный JSON")
    sp_case_report = case_sub.add_parser("report")
    sp_case_report.add_argument("paths", nargs="+", help="Case specs или passport JSON")
    sp_case_report.add_argument("--out", default=None, help="Куда записать markdown-таблицу")
    sp_case_dossier = case_sub.add_parser("dossier")
    sp_case_dossier.add_argument("paths", nargs="+", help="Case specs или passport JSON")
    sp_case_dossier.add_argument("--out", default=None, help="Куда записать markdown-досье")

    sp_benchmark = sub.add_parser(
        "benchmark", help="SPOOF-RU/IDIOSHIFT-RU manifest, artifacts and blind scoring"
    )
    _add_global(sp_benchmark)
    benchmark_sub = sp_benchmark.add_subparsers(dest="benchmark_cmd", required=True)
    benchmark_sub.add_parser("schema", help="Print the canonical JSON Schema")
    sp_benchmark_validate = benchmark_sub.add_parser("validate")
    sp_benchmark_validate.add_argument("manifest")
    sp_benchmark_validate.add_argument(
        "--root", default=None, help="Also verify packaged text paths/hashes under ROOT"
    )
    sp_benchmark_score = benchmark_sub.add_parser("score")
    sp_benchmark_score.add_argument("manifest")
    sp_benchmark_score.add_argument("truth")
    sp_benchmark_score.add_argument("submission")
    sp_benchmark_score.add_argument(
        "--truth-sha256",
        required=True,
        help="Independently published SHA-256 commitment of the exact truth file",
    )
    sp_benchmark_score.add_argument("--boundary-tolerance", type=int, default=0)
    sp_benchmark_score.add_argument("--segment-iou", type=float, default=0.5)
    sp_benchmark_score.add_argument("--bootstrap-iters", type=int, default=1000)
    sp_benchmark_score.add_argument("--seed", type=int, default=42)
    sp_benchmark_score.add_argument(
        "--segmentation-bootstrap-unit",
        choices=("work", "document"),
        default=None,
        help="Required when a registered segmentation endpoint is scored",
    )
    sp_benchmark_score.add_argument(
        "--root",
        required=True,
        help="Required benchmark package root for exact artifact/hash/offset verification",
    )
    sp_benchmark_score.add_argument("--out", default=None)

    sp_invariance = sub.add_parser(
        "invariance", help="Evaluate precomputed OOF predictions across nuisance factors"
    )
    _add_global(sp_invariance)
    sp_invariance.add_argument("table", help="CSV with true_label, pred_label and metadata")
    sp_invariance.add_argument(
        "--factors", nargs="+", default=["source", "edition"],
        help="Metadata columns to slice and diagnose",
    )
    sp_invariance.add_argument("--author-field", default="author")
    sp_invariance.add_argument("--cluster-fields", nargs="+", default=["author", "work"])
    sp_invariance.add_argument("--bootstrap-iters", type=int, default=1000)
    sp_invariance.add_argument("--seed", type=int, default=42)
    sp_invariance.add_argument("--out", default=None)

    sp_verse = sub.add_parser(
        "verse", help="Advisory verse/prose and form screening of raw texts"
    )
    verse_sub = sp_verse.add_subparsers(dest="verse_cmd", required=True)
    sp_vs = verse_sub.add_parser("screen")
    sp_vs.add_argument("paths", nargs="+")
    sp_vs.add_argument(
        "--fail-on",
        action="append",
        default=[],
        choices=("verse", "mixed", "undetermined"),
    )
    sp_vs.add_argument("--out", default=None)
    sp_vg = verse_sub.add_parser("guard")
    sp_vg.add_argument("--target", required=True)
    sp_vg.add_argument("--panel-root", required=True)
    sp_vg.add_argument("--hypothesis", action="append", default=[])
    sp_vg.add_argument("--min-candidates", type=int, default=2)
    sp_vg.add_argument("--fail-on-abstain", action="store_true")
    sp_vg.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "verse":
        import pathlib
        from .verse.errors import VerseContractError, VerseScreenError
        from .verse.scan import guard_paths, screen_paths

        def _validate_out_path(out_raw: str | None, protected_roots: list[str]) -> pathlib.Path | None:
            if out_raw is None:
                return None
            out_path = pathlib.Path(out_raw)
            if out_path.suffix.lower() == ".txt":
                raise VerseContractError(
                    f"--out must not write to a .txt file (risk of overwriting raw text): {out_path}"
                )
            out_resolved = out_path.resolve()
            for raw_in in protected_roots:
                in_resolved = pathlib.Path(raw_in).resolve()
                if out_resolved == in_resolved or in_resolved in out_resolved.parents:
                    raise VerseContractError(
                        f"--out must not overwrite or reside inside input path {raw_in}: {out_path}"
                    )
            return out_path

        if args.verse_cmd == "screen":
            out_path = _validate_out_path(args.out, list(args.paths))
            data = screen_paths(args.paths)
            a0_count = sum(
                1
                for row in data["files"]
                if "A0_no_line_structure" in row["screen"]["reasons"]
            )
            if a0_count:
                logging.getLogger("stylo.cli").warning(
                    "Обнаружено %d файл(ов) без строчной разметки (A0_no_line_structure); "
                    "запускайте проверку на сыром корпусе до `stylo clean` (например, input/).",
                    a0_count,
                )
            failed = sorted(
                {row["screen"]["kind"] for row in data["files"]} & set(args.fail_on)
            )
        else:
            out_path = _validate_out_path(args.out, [args.target, args.panel_root])
            data = guard_paths(
                args.target,
                args.panel_root,
                hypothesis=args.hypothesis,
                min_candidates=args.min_candidates,
            )
            if "A0_no_line_structure" in data["target"]["screen"]["reasons"]:
                logging.getLogger("stylo.cli").warning(
                    "Целевой файл не имеет строчной разметки (A0_no_line_structure); "
                    "запускайте проверку на сыром тексте до `stylo clean`."
                )
            panel_a0 = sum(
                entry["a0_no_line_structure_count"] for entry in data["panel"].values()
            )
            if panel_a0:
                logging.getLogger("stylo.cli").warning(
                    "В панели обнаружено %d файл(ов) без строчной разметки (A0_no_line_structure).",
                    panel_a0,
                )
            failed = (
                ["abstain"]
                if args.fail_on_abstain and data["decision"] == "abstain"
                else []
            )
        rendered = dumps_strict(data, indent=2)
        if out_path is not None:
            dump_strict(data, out_path)
        try:
            print(rendered)
        except BrokenPipeError:
            pass
        if failed:
            raise VerseScreenError(f"verse {args.verse_cmd}: policy failed for {failed}")
        return 0

    cfg = _cfg(args)
    if getattr(args, "candidate_author", None) is not None:
        cfg = with_overrides(cfg, {"deployment.candidate_authors": args.candidate_author})

    if args.cmd == "validate-corpus":
        from .corpus_tools import validate_corpus
        validate_corpus.run(cfg, report_only=args.report_only)
    elif args.cmd == "clean":
        from .pipeline import clean
        clean.run(cfg)
    elif args.cmd == "split":
        from .pipeline import split
        split.run(cfg, leave_out=args.leave_out)
    elif args.cmd == "verify-evaluation-corpus":
        from .dataset import resolve_dataset
        from .domain.work_weighting import resolve_training_weighting
        from .eval.provenance import prepare_scientific_evaluation

        weighting = resolve_training_weighting(
            cfg.get_path("evaluation.training_weighting")
        )
        ds = resolve_dataset(
            cfg,
            weighting,
            exclude_authors=set(
                cfg.get_path("corpus_policy.exclude_from_benchmark", []) or []
            ),
            unknown_name=cfg.get_path(
                "corpus_policy.unknown_dir_name",
                "unknown",
            ),
        )
        context = prepare_scientific_evaluation(
            cfg,
            ds,
            weighting,
        )
        print(
            "evaluation corpus OK: "
            f"weighting={context.weighting} rows={len(context)} "
            f"works={len(set(context.groups))} "
            f"isolation_receipt={context.isolation_receipt_sha256}"
        )
    elif args.cmd == "warm":
        from .corpus import load_dataset
        from .dataset import resolve_fragment_roots
        from .features.reps import make_rep_cache
        ds = load_dataset(resolve_fragment_roots(cfg).train_root)
        make_rep_cache(cfg).warm(list(ds.texts), n_process=cfg.get_path("language.parse_n_process", 4))
    elif args.cmd == "train":
        from .pipeline import train
        from .domain.work_weighting import resolve_training_weighting
        receipt = train.run(
            cfg,
            weighting=resolve_training_weighting(
                cfg.get_path("evaluation.training_weighting")
            ),
        )
        print(
            dumps_strict(
                {
                    "bundle_version": receipt["bundle_version"],
                    "bundle_token": receipt["bundle_token"],
                    "training_weighting": receipt["training_weighting"],
                },
                sort_keys=True,
            )
        )
    elif args.cmd == "predict":
        from .pipeline import predict
        predict.run(cfg, unknown_dir=args.unknown_dir, target_work=args.target_work,
                    expected_bundle_token=args.model_bundle_token)
    elif args.cmd == "analyze":
        from .config import deployment_candidates
        from .domain.work_weighting import resolve_training_weighting
        from .pipeline import clean, split, train, predict
        from .corpus_tools import validate_corpus
        from .report import build
        target = predict._work_id(args.target_work)
        panel = deployment_candidates(cfg)  # Reject implicit/invalid panels before writes.
        validate_corpus.validate_threshold(cfg.get_path("corpus_policy.near_dup_threshold", 0.4))
        weighting = resolve_training_weighting(cfg.get_path("evaluation.training_weighting"))
        clean.run(cfg)
        validate_corpus.run(cfg, target_work_id=target, reference_authors=panel)
        split.run(cfg, leave_out=(target,))
        receipt = train.run(cfg, weighting=weighting)
        pinned = with_overrides(cfg, {"deployment.expected_bundle_token": receipt["bundle_token"]})
        predict.run(pinned, target_work=target, expected_bundle_token=receipt["bundle_token"])
        build.run(pinned, target_work=target, prediction_only=True)
    elif args.cmd == "lobo":
        from .eval.lobo import (
            build_generic_lobo_fold_manifest,
            format_top_candidates,
            lobo_evaluate,
            validate_generic_lobo_result,
        )
        from .eval.metrics import (
            AuthorClusteredInferenceSpec,
            summarize_book_results,
        )
        from .domain.work_weighting import resolve_training_weighting
        from .dataset import resolve_dataset
        weighting = resolve_training_weighting(cfg.get_path("evaluation.training_weighting"))
        ds = resolve_dataset(cfg, weighting,
                             exclude_authors=set(cfg.get_path("corpus_policy.exclude_from_benchmark", []) or []),
                             unknown_name=cfg.get_path("corpus_policy.unknown_dir_name", "unknown"))
        fold_manifest = build_generic_lobo_fold_manifest(
            ds,
            max_books=args.max_books,
        )
        inference_spec = AuthorClusteredInferenceSpec.build(
            iterations=cfg.get_path("evaluation.bootstrap_iters", 1000),
            confidence_level=cfg.get_path("evaluation.ci_level", 0.95),
            seed=cfg.get_path("seed", 42),
        )
        df, _, _ = lobo_evaluate(cfg, ds, spec=args.model, max_books=args.max_books, weighting=weighting)
        validate_generic_lobo_result(df, fold_manifest)
        s = summarize_book_results(
            df["true_label"].to_numpy(),
            df["pred_label"].to_numpy(),
            df["rank"].to_numpy(),
            probability_class_order=fold_manifest.probability_class_order,
            metric_label_order=fold_manifest.metric_label_order,
            book_authors=fold_manifest.book_authors,
            inference_spec=inference_spec,
        )
        print(f"\nLOBO[{args.model}]: acc={s['accuracy']} macroF1={s['macro_f1']} top2={s['top2']}")
    elif args.cmd == "sweep":
        from .eval.sweep import run_sweep, format_sweep_table
        from .domain.work_weighting import CHUNK_WEIGHTED_LEGACY, resolve_training_weighting
        from .dataset import resolve_dataset
        weighting = resolve_training_weighting(cfg.get_path("evaluation.training_weighting"))
        ds = resolve_dataset(cfg, weighting,
                             exclude_authors=set(cfg.get_path("corpus_policy.exclude_from_benchmark", []) or []),
                             unknown_name=cfg.get_path("corpus_policy.unknown_dir_name", "unknown"))
        sw = run_sweep(cfg, ds, strategy="lobo" if args.lobo else "gkf",
                       include_baselines=not args.no_baselines, weighting=weighting)
        table = format_sweep_table(sw["table"])
        print(table)
        import hashlib as _hl
        import pathlib as _pl
        from .eval.provenance import safe_exploratory_dir, safe_write_batch
        from .pipeline.train import _attestation
        strategy = "lobo" if args.lobo else "gkf"
        docs = _pl.Path(cfg.get_path("paths.docs", "docs"))
        if weighting != CHUNK_WEIGHTED_LEGACY:
            docs = safe_exploratory_dir(docs, "exploratory", "work_balanced")   # symlink-safe
        else:
            docs.mkdir(parents=True, exist_ok=True)
        # v2: the GKF/LOBO proxy routes groups to needs_groups baselines (cross-engine estimand
        # uniformity). This group-aware routing differs from the historical sweep, so the output
        # uses a versioned name and never silently overwrites sweep_table.*.
        csv_text = sw["table"].to_csv(index=False)
        _h = lambda t: _hl.sha256(t.encode("utf-8")).hexdigest()
        prov_json = dumps_strict({
            "schema_version": "stylo.sweep.v2.provenance",
            "training_weighting": weighting, "strategy": strategy,
            "dataset_contract": getattr(ds.provenance, "loader_kind", None),
            "rows_digest": getattr(ds.provenance, "rows_digest", None),
            "attestation": _attestation(cfg),
            "files": {"sweep_table.v2.csv": _h(csv_text), "sweep_table.v2.txt": _h(table)},
            "note": f"v2 ({strategy}): proxy routes groups to needs_groups baselines",
        }, indent=2) + "\n"
        published = safe_write_batch(
            docs,
            {
                "sweep_table.v2.txt": table,
                "sweep_table.v2.csv": csv_text,
                "sweep_table.v2.provenance.json": prov_json,
            },
            publication_id="sweep-table-v2",
        )
        print(f"atomic sweep generation → {published['sweep_table.v2.txt'].parent}")
    elif args.cmd == "evaluate":
        import pathlib
        from .eval.lobo import write_book_report
        from .eval.final import run_final, format_final
        from .eval.provenance import assert_headline_write_allowed, safe_exploratory_dir
        from .domain.work_weighting import CHUNK_WEIGHTED_LEGACY, resolve_training_weighting
        from .dataset import resolve_dataset
        weighting = resolve_training_weighting(cfg.get_path("evaluation.training_weighting"))
        ds = resolve_dataset(cfg, weighting,
                             exclude_authors=set(cfg.get_path("corpus_policy.exclude_from_benchmark", []) or []),
                             unknown_name=cfg.get_path("corpus_policy.unknown_dir_name", "unknown"))
        out = run_final(cfg, ds, weighting=weighting)
        txt = format_final(out["table"], out["results"])
        print(txt)
        docs = pathlib.Path(cfg.get_path("paths.docs", "docs"))
        if weighting == CHUNK_WEIGHTED_LEGACY:
            assert_headline_write_allowed(weighting)   # fail-closed: only legacy writes headline
            # docs/final_comparison.* and docs/lobo_books.txt are FROZEN legacy baseline and
            # CI-sign-erratum sources. A fresh legacy recompute is written to the exploratory
            # namespace and NEVER overwrites the frozen headline (the canonical committed artifact).
            from .eval.ci_erratum import assert_publish_target_not_frozen
            rec = safe_exploratory_dir(docs, "exploratory", "legacy_recompute")
            (rec / "final_comparison.txt").write_text(txt, encoding="utf-8")
            out["table"].to_csv(rec / "final_comparison.csv", index=False)
            write_book_report(out["results"]["stylo"]["df"], rec / "lobo_books.txt")
            for _name in ("final_comparison.csv", "final_comparison.txt"):
                assert_publish_target_not_frozen(rec / _name)   # belt-and-suspenders: exploratory, not frozen docs/
            print(f"legacy recompute → {rec} (frozen docs/final_comparison.* untouched)")
        else:
            import hashlib as _hl
            from .eval.lobo import format_book_report
            from .eval.provenance import safe_write_batch
            from .pipeline.train import _attestation
            wbdir = safe_exploratory_dir(docs, "exploratory", "work_balanced")   # symlink-safe dir
            # WB CSV carries the five per-row provenance fields (byte-parity does not apply here)
            prov = out["provenance"]; per = prov["per_spec"]
            wb_table = out["table"].copy()
            wb_table["suite_weighting"] = prov["suite_weighting"]
            wb_table["dataset_contract"] = prov["dataset_contract"]
            wb_table["estimator_training_weighting"] = wb_table["model"].map(
                lambda m: per.get(m, {}).get("estimator_training_weighting"))
            wb_table["variant_role"] = wb_table["model"].map(lambda m: per.get(m, {}).get("variant_role"))
            wb_table["claim_status"] = wb_table["model"].map(lambda m: per.get(m, {}).get("claim_status"))
            csv_text = wb_table.to_csv(index=False)
            books_text = format_book_report(out["results"]["stylo"]["df"])
            outputs = {n: _hl.sha256(t.encode("utf-8")).hexdigest()
                       for n, t in {"final_comparison.txt": txt, "final_comparison.csv": csv_text,
                                    "lobo_books.txt": books_text}.items()}
            run_prov = {**prov, "attestation": _attestation(cfg), "output_sha256": outputs}
            published = safe_write_batch(
                wbdir,
                {
                    "final_comparison.txt": txt,
                    "final_comparison.csv": csv_text,
                    "lobo_books.txt": books_text,
                    "run_provenance.json": dumps_strict(run_prov, indent=2) + "\n",
                },
                publication_id="work-balanced-final-v1",
            )
            print(f"atomic evaluation generation → {published['run_provenance.json'].parent}")
    elif args.cmd == "fetch-classics":
        from .corpus_tools import fetch_classics
        fetch_classics.run(cfg)
    elif args.cmd == "report":
        from .report import build
        build.run(cfg, target_work=args.target_work, prediction_only=args.prediction_only,
                  result_id=args.result_id)
    elif args.cmd == "case":
        from .cases import cli as case_cli
        if args.case_cmd == "run":
            data = case_cli.run_spec(args.spec, out=args.out)
            print(dumps_strict(data, indent=2))
        elif args.case_cmd == "rank":
            data = case_cli.rank(args.paths, out=args.out)
            print(dumps_strict(data, indent=2))
        elif args.case_cmd == "report":
            print(case_cli.report(args.paths, out=args.out))
        elif args.case_cmd == "dossier":
            print(case_cli.dossier(args.paths, out=args.out))
        else:  # pragma: no cover
            parser.error(f"Неизвестная case-команда {args.case_cmd}")
    elif args.cmd == "benchmark":
        import dataclasses
        import pathlib
        from .benchmarks import (
            MANIFEST_SCHEMA,
            load_manifest,
            score_files,
            verify_manifest_artifacts,
        )

        if args.benchmark_cmd == "schema":
            data = MANIFEST_SCHEMA
        elif args.benchmark_cmd == "validate":
            manifest = load_manifest(args.manifest)
            data = {
                "valid": True,
                "dataset": dataclasses.asdict(manifest.dataset),
                "task_types": list(manifest.task_types),
                "n_documents": len(manifest.documents),
                "split_counts": {
                    split: sum(document.split == split for document in manifest.documents)
                    for split in sorted({document.split for document in manifest.documents})
                },
            }
            if args.root:
                data["artifacts"] = verify_manifest_artifacts(manifest, args.root).to_dict()
        elif args.benchmark_cmd == "score":
            manifest = load_manifest(args.manifest)
            score = score_files(
                manifest,
                args.manifest,
                args.truth,
                args.submission,
                artifact_root=args.root,
                expected_truth_sha256=args.truth_sha256,
                boundary_tolerance=args.boundary_tolerance,
                segment_iou_threshold=args.segment_iou,
                bootstrap_iters=args.bootstrap_iters,
                seed=args.seed,
                segmentation_bootstrap_unit=args.segmentation_bootstrap_unit,
            )
            data = score.to_dict()
        else:  # pragma: no cover
            parser.error(f"Неизвестная benchmark-команда {args.benchmark_cmd}")
        rendered = dumps_strict(data, indent=2)
        if getattr(args, "out", None):
            dump_strict(data, args.out)
        print(rendered)
    elif args.cmd == "invariance":
        import pathlib
        import pandas as pd
        from .eval.invariance import evaluate_predictions

        table = pd.read_csv(args.table)
        required = {"true_label", "pred_label", args.author_field, *args.cluster_fields, *args.factors}
        missing = sorted(required - set(table.columns))
        if missing:
            parser.error(f"CSV не содержит обязательные колонки: {missing}")
        metadata = {column: table[column].to_numpy(dtype=object) for column in table.columns}
        report = evaluate_predictions(
            table["true_label"].to_numpy(dtype=object),
            table["pred_label"].to_numpy(dtype=object),
            metadata,
            factors=args.factors,
            author_field=args.author_field,
            cluster_fields=args.cluster_fields,
            bootstrap_iters=args.bootstrap_iters,
            seed=args.seed,
        )
        rendered = dumps_strict(report.to_dict(), indent=2)
        if args.out:
            dump_strict(report.to_dict(), args.out)
        print(rendered)
    else:  # pragma: no cover
        parser.error(f"Неизвестная команда {args.cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
