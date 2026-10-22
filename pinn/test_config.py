"""Regression checks for the configuration-only v9.11.1 refactor."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import config
from .diagnostics import TRAINING_DIAGNOSTIC_FIELDS
from .run_benchmark import (add_training_arguments, build_argument_parser,
                            parse_benchmark_arguments, source_fingerprint)
from .train import TrainingConfig, train_pinn
from .synthetic import make_case

# Frozen PRE-refactor defaults (source 137f318309fb).
ORIGINAL_CLI = {
    "workers": 1,
    "selection": "stable",
    "cv_folds": 3,
    "stability_samples": 3,
    "adaptive_curvature": False,
    "curvature_method": "autodiff",
    "curvature_penalty": "l2",
    "curvature_epsilon": 1,
    "regularization_coordinate": "log_mass",
    "refinement_grid": "full",
    "selection_rule": "discrepancy",
    "spectrum_curvature_weight": 0.01,
    "discrepancy_factor": 3,
    "model_error": 0.002,
    "center_bound": 0.003,
    "center_prior_std": 0.0015,
    "center_mode": "compatible",
    "continuation": True,
    "candidate_validation": True,
    "refit_policy": "resolved",
    "full_spline_weight": 0.01,
    "selection_cache": None,
    "cv_discrepancy": False,
    "reliability": True,
    "adaptive_floor": 0.2,
    "refit_pretrain_steps": 1000,
    "mesh_check": True,
    "measurement_noise": None,
    "adam_steps": 2500,
    "lbfgs_steps": 250,
    "smooth_weight": None,
    "curvature_candidates": None,
    "tail_weight": 0,
    "spline_weight": None,
    "spline_points": 281,
    "spline_smoothing": None,
    "pretrain_steps": 200,
    "restarts": 3,
    "hidden": None,
    "depth": None,
    "activation": "tanh",
    "output_activation": "softplus",
    "coordinate": "auto",
    "coordinate_scale": 0.05,
    "learning_rate": 0.001,
    "anchor_center": True,
    "integration_points": 70,
    "quadrature": "trapezoid",
    "seed": 2026,
    "split_seed": None,
    "init_seed": None
}


class ConfigurationTests(unittest.TestCase):
    def test_original_cli_defaults_unchanged(self):
        parser = argparse.ArgumentParser()
        add_training_arguments(parser)
        actual = vars(parser.parse_args([]))
        self.assertEqual({key:actual[key] for key in ORIGINAL_CLI}, ORIGINAL_CLI)

    def test_original_real_cli_defaults_unchanged(self):
        parser = build_argument_parser("real")
        actual = vars(parser.parse_args([]))
        expected = dict(ORIGINAL_CLI, adam_steps=1200, lbfgs_steps=120, quadrature="cell")
        self.assertEqual({k:actual[k] for k in ORIGINAL_CLI}, expected)

    def test_desktop_profile_equals_original_bat_flags(self):
        for kind, workers in (("real", 6), ("synthetic", 3)):
            with self.subTest(kind=kind):
                parser = build_argument_parser(kind, "desktop")
                actual = vars(parser.parse_args([]))
                expected = dict(ORIGINAL_CLI, hidden=32, depth=2, coordinate="log",
                                workers=workers, adam_steps=1200, lbfgs_steps=120,
                                quadrature="cell" if kind=="real" else "trapezoid")
                self.assertEqual({k:actual[k] for k in ORIGINAL_CLI}, expected)

    def test_explicit_cli_wins_regardless_of_profile_position(self):
        for tokens in (["--hidden", "48", "--profile", "desktop"],
                       ["--profile", "desktop", "--hidden", "48"]):
            _, args = parse_benchmark_arguments("real", tokens)
            self.assertEqual(args.hidden,48)
            self.assertEqual(args.depth,2)
            self.assertEqual(args.workers,6)
            self.assertEqual(args.refit_policy,"resolved")

    def test_central_settings_are_used_by_both_entrypoints(self):
        with patch.dict(config.DESKTOP_DEFAULTS, hidden=17, depth=4), \
             patch.dict(config.COMMON_DEFAULTS, model_error=.004):
            for kind in ("real","synthetic"):
                _, args = parse_benchmark_arguments(kind, ["--profile","desktop"])
                self.assertEqual((args.hidden,args.depth,args.model_error),(17,4,.004))

    def test_profile_dictionaries_are_not_mutated_by_cli(self):
        with patch.dict(config.COMMON_DEFAULTS, curvature_candidates=[1e-8,1e-6]):
            one = config.launch_defaults("real","desktop")
            one["curvature_candidates"].append(1.)
            two = config.launch_defaults("real","desktop")
            self.assertEqual(two["curvature_candidates"],[1e-8,1e-6])
        with self.assertRaises(ValueError): config.launch_defaults("unknown")
        with self.assertRaises(ValueError): config.launch_defaults("real","unknown")

    def test_configuration_typos_fail_loudly(self):
        with patch.dict(config.COMMON_DEFAULTS, hiddden=7):
            with self.assertRaisesRegex(ValueError,"hiddden"):
                build_argument_parser("real")
        with patch.dict(config.DESKTOP_DEFAULTS, hiddden=7):
            with self.assertRaisesRegex(ValueError,"hiddden"):
                build_argument_parser("real","desktop")

    def test_invalid_choices_in_settings_are_rejected(self):
        with patch.dict(config.DESKTOP_DEFAULTS, coordinate="typo"), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as error:
                parse_benchmark_arguments("real",["--profile","desktop"])
            self.assertEqual(error.exception.code,2)

    def test_existing_validation_applies_to_settings(self):
        with patch.dict(config.DESKTOP_DEFAULTS, adam_steps=-1), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as error:
                parse_benchmark_arguments("real",["--profile","desktop"])
            self.assertEqual(error.exception.code,2)

    def test_show_config_does_not_load_data_or_write_results(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"must_not_exist"
            for module in ("pinn.benchmark_real","pinn.run_benchmark"):
                command = [sys.executable,"-m",module,"--profile","desktop",
                           "--show-config","--output",str(output)]
                if module.endswith("benchmark_real"):
                    command += ["--data",str(Path(directory)/"missing_data")]
                process = subprocess.run(command,cwd=root,capture_output=True,text=True,
                                         encoding="utf-8",timeout=60)
                self.assertEqual(process.returncode,0,process.stderr)
                report = json.loads(process.stdout)
                self.assertEqual(report["algorithm_version"],config.MODEL_VERSION)
                self.assertEqual(report["arguments"]["hidden"],32)
                self.assertEqual(report["source_sha256"],source_fingerprint())
                self.assertFalse(output.exists())
            # A disabled diagnostic mechanism must not advertise an old PNG as refreshed.
            from .run_benchmark import report_header
            _, args = parse_benchmark_arguments("real", [
                "--no-gradient-diagnostics","--loss-balance","off",
                "--ensemble-seed-members","0","--ensemble-noise-members","0",
                "--output",directory])
            (Path(directory)/"old_diagnostics.png").touch()
            header=report_header("test",args,"now",["old"],["old"],"завершён")
            images=next(line for line in header if line.startswith("Обновлённые PNG"))
            self.assertIn("old.png",images)
            self.assertNotIn("old_diagnostics.png",images)

    def test_low_level_training_config_keeps_compatibility(self):
        from .config import TrainingConfig as CentralTrainingConfig
        self.assertIs(TrainingConfig,CentralTrainingConfig)
        self.assertEqual({key:value for key,value in asdict(TrainingConfig()).items() if key not in TRAINING_DIAGNOSTIC_FIELDS},{"hidden":64,"depth":3,"activation":"tanh","output":"softplus","curvature_penalty":"l2","curvature_epsilon":1,"regularization_coordinate":"physical","coordinate":"linear","coordinate_scale":0.05,"smooth_weight":0.00001,"spectrum_curvature_weight":0,"tail_weight":0.01,"adam_steps":25000,"lbfgs_steps":2500,"learning_rate":0.0003,"dense_points":281,"pretrain_steps":200,"spline_weight":0,"spline_points":281,"spline_smoothing":0,"interpolate_spline":False,"adaptive_curvature":False,"adaptive_floor":0.2,"adaptive_pilot_weight":1e-7,"pretrain_max_steps":1000,"pretrain_tolerance":0.01,"curvature_method":"finite_difference","field_shift":0,"center_prior_std":0.0015,"center_prior_weight":0})

    def test_small_training_matches_pre_refactor_values(self):
        case=make_case("gaussian",n_field=21,n_local=20)
        cfg=TrainingConfig(hidden=6,depth=2,adam_steps=4,lbfgs_steps=2,
                           pretrain_steps=0,dense_points=21)
        result=train_pinn(case.forward_matrix,case.noisy_spectrum,case.local_field,
                          config=cfg,seed=314)
        np.testing.assert_allclose(result.spectrum,[0,0,0.0007738279563896335,0.022693108660956546,0.06672212037657756,0.1451262346762896,0.2659213517602137,0.43606711998385284,0.66152729990319,0.947377989207229,1.2979807221112627,0.8906138953540179,0.5846069657854567,0.36217206313279593,0.20747482476899137,0.10629696809143196,0.045837690277949324,0.01460626292512235,0.00046674585909297424,0,0],rtol=1e-12,atol=1e-13)
        np.testing.assert_allclose(result.distribution,[0,2.868115287183115,5.118818483840799,6.8023230436787205,7.969302667342583,8.671240536312625,8.960652085867904,8.891154168660693,8.517376972331734,7.894736583350927,7.079101660867778,6.126395642042479,5.092176723010339,4.031233323060214,2.9972249849588164,2.04238956224269,1.2173284479463193,0.5708733730279933,0.1500314566492699,0],rtol=1e-12,atol=1e-13)
        self.assertAlmostEqual(result.final_loss,0.021140342277775573,places=13)


if __name__ == "__main__":
    unittest.main()

