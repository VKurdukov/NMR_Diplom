from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .diagnostics import (LOSS_NAMES, balanced_multipliers, diagnostic_peaks,
                          loss_gradient_statistics, match_peaks, stability_ensemble,
                          validate_diagnostic_options)
from .kernel import build_forward_matrix
from .synthetic import make_case
from .train import TrainingConfig, fit_with_validation, train_pinn


class GradientDiagnosticTests(unittest.TestCase):
    def test_gradient_norms_chain_rule_and_no_grad_accumulation(self):
        parameter = torch.tensor([2.,-1.],dtype=torch.float64,requires_grad=True)
        parameter.grad = torch.tensor([7.,8.],dtype=torch.float64)
        zero = parameter.new_zeros(())
        terms = dict.fromkeys(LOSS_NAMES,zero)
        terms.update(data=parameter.square().sum(), spline=-parameter.square().sum(),
                     curvature=(parameter.sum()**2))
        weights = dict.fromkeys(LOSS_NAMES,0.)
        weights.update(data=1.,spline=.25,curvature=.1)
        result = loss_gradient_statistics(terms,weights,[parameter])
        self.assertAlmostEqual(result["terms"]["data"]["raw_norm"],np.sqrt(20.))
        self.assertAlmostEqual(result["terms"]["spline"]["weighted_norm"],.25*np.sqrt(20.))
        self.assertAlmostEqual(result["terms"]["spline"]["cosine_data"],-1.)
        self.assertEqual(result["terms"]["center"]["weighted_norm"],0.)
        self.assertIsNone(result["terms"]["center"]["cosine_data"])
        expected = torch.autograd.grad(sum(weights[key]*value for key,value in terms.items()),parameter)[0]
        self.assertAlmostEqual(result["total_norm"],float(torch.linalg.vector_norm(expected)))
        np.testing.assert_array_equal(parameter.grad.numpy(),[7.,8.])
        self.assertAlmostEqual(sum(row["norm_share"] for row in result["terms"].values()),1.)

    def test_bounded_balancing_preserves_data_and_disabled_terms(self):
        rows = {key:dict(weighted_norm=1.,coefficient=1.) for key in LOSS_NAMES}
        rows["curvature"]["weighted_norm"] = 1e9
        rows["spline"]["weighted_norm"] = 1e-9
        rows["tail"]["coefficient"] = 0.
        rows["center"]["weighted_norm"] = 0.
        cfg = TrainingConfig(balance_ema=0.)
        current = dict.fromkeys(LOSS_NAMES,1.)
        updated = balanced_multipliers(dict(terms=rows),current,cfg)
        self.assertEqual(updated["data"],1.)
        self.assertEqual(updated["curvature"],.5)
        self.assertEqual(updated["spline"],2.)
        self.assertEqual(updated["tail"],1.)
        self.assertEqual(updated["center"],1.)
        self.assertEqual(current,dict.fromkeys(LOSS_NAMES,1.))
        rows["data"]["weighted_norm"] = 0.
        self.assertEqual(balanced_multipliers(dict(terms=rows),current,cfg),current)

    def small_fit(self, **options):
        case=make_case("gaussian",n_field=25,n_local=20)
        cfg=TrainingConfig(hidden=8,depth=1,adam_steps=12,lbfgs_steps=3,
                           pretrain_steps=0,dense_points=21,balance_interval=2)
        cfg=replace(cfg,**options)
        return train_pinn(case.forward_matrix,case.noisy_spectrum,case.local_field,seed=97,config=cfg)

    def test_diagnostic_only_does_not_change_optimization(self):
        plain=self.small_fit()
        diagnostic=self.small_fit(gradient_diagnostics=True)
        np.testing.assert_array_equal(plain.spectrum,diagnostic.spectrum)
        np.testing.assert_array_equal(plain.distribution,diagnostic.distribution)
        self.assertEqual(plain.final_loss,diagnostic.final_loss)
        self.assertNotIn("gradient_diagnostics",plain.checkpoint)
        self.assertIn("gradient_diagnostics",diagnostic.checkpoint)

    def test_anneal_finishes_on_original_fixed_objective(self):
        result=self.small_fit(gradient_diagnostics=True,loss_balance="anneal")
        record=result.checkpoint["gradient_diagnostics"]
        self.assertEqual(record["anneal_steps"],6)
        self.assertEqual(record["final_multipliers"],dict.fromkeys(LOSS_NAMES,1.))
        self.assertEqual(record["history"][-1]["phase"],"final_fixed")
        self.assertTrue(any(row["multipliers"]["curvature"]!=1. for row in record["history"]))
        terms=result.checkpoint["loss_terms"]
        total=sum(terms[key] for key in ("data_mse","weighted_spline","weighted_curvature",
                                        "weighted_spectrum_curvature","weighted_tail","weighted_center"))
        self.assertAlmostEqual(total,result.final_loss,places=13)
        for event in record["history"]:
            self.assertEqual(event["multipliers"]["data"],1.)
            self.assertEqual(event["multipliers"]["spline"],1.)  # disabled, not revived
            if event["phase"]!="anneal":
                self.assertEqual(event["multipliers"],dict.fromkeys(LOSS_NAMES,1.))

    def test_higher_order_autodiff_gradients_are_finite(self):
        result=self.small_fit(gradient_diagnostics=True,loss_balance="anneal",
                              curvature_method="autodiff",regularization_coordinate="log_mass",
                              coordinate="log",smooth_weight=1e-7)
        for event in result.checkpoint["gradient_diagnostics"]["history"]:
            for record in event["terms"].values():
                self.assertTrue(np.isfinite(record["weighted_norm"]))
                if record["cosine_data"] is not None:
                    self.assertLessEqual(abs(record["cosine_data"]),1.)

    def test_invalid_diagnostic_settings_fail_before_training(self):
        for options in (dict(balance_interval=0),dict(balance_ema=1.),dict(balance_fraction=1.),
                        dict(balance_min=2.),dict(balance_max=.5),dict(gradient_epsilon=0.),
                        dict(ensemble_seed_members=True),dict(ensemble_noise_members=-1),
                        dict(ensemble_points=3),dict(peak_prominence=0.),
                        dict(ensemble_noise_scale=float("nan")),dict(peak_match_tolerance=0.),
                        dict(loss_balance="unknown"),dict(unknown_key=1)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate_diagnostic_options(options)


class EnsembleDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.case=make_case("double_gaussian",seed=16,n_field=25,n_local=20)
        self.cfg=TrainingConfig(hidden=6,depth=1,adam_steps=2,lbfgs_steps=0,
                                 pretrain_steps=0,dense_points=15)
        self.mask=np.ones(25,dtype=bool);self.mask[::5]=False
        self.base=train_pinn(self.case.forward_matrix,self.case.noisy_spectrum,self.case.local_field,
                             config=self.cfg,train_mask=self.mask,seed=26)
        self.options=dict(ensemble_seed_members=2,ensemble_noise_members=2,ensemble_points=101)

    def ensemble(self,target):
        received=[]
        def callback(values,seed):
            received.append((values.copy(),seed))
            self.assertTrue(np.all(values[~self.mask]==0.))
            return train_pinn(self.case.forward_matrix,values,self.case.local_field,
                              config=self.cfg,train_mask=self.mask,seed=seed),1.
        result=stability_ensemble(self.base,callback,target,self.mask,.01,26,self.options)
        return result,received

    def test_test_labels_are_removed_and_cannot_change_ensemble(self):
        original=self.case.noisy_spectrum.copy()
        first,_=self.ensemble(original)
        changed=original.copy();changed[~self.mask]=1e6
        second,_=self.ensemble(changed)
        for group in ("seed","noise"):
            np.testing.assert_array_equal(first["groups"][group]["profiles"],second["groups"][group]["profiles"])
        np.testing.assert_array_equal(self.case.noisy_spectrum,original)
        self.assertEqual(first["source_points"],int(self.mask.sum()))

    def test_seed_and_noise_groups_are_separate_and_deterministic(self):
        first,received=self.ensemble(self.case.noisy_spectrum)
        second,_=self.ensemble(self.case.noisy_spectrum)
        for group in ("seed","noise"):
            np.testing.assert_array_equal(first["groups"][group]["profiles"],second["groups"][group]["profiles"])
        np.testing.assert_array_equal(received[0][0],received[1][0])
        self.assertNotEqual(received[0][1],received[1][1])
        self.assertEqual(received[2][1],received[3][1])
        self.assertEqual(received[2][1],26)
        self.assertFalse(np.array_equal(received[2][0][self.mask],received[3][0][self.mask]))
        self.assertIn("NOT a confidence interval",first["interpretation"])

    def test_peak_diagnostics_do_not_fix_peak_count(self):
        grid=np.linspace(0,.2,1001)
        density=sum(np.exp(-.5*((grid-center)/.003)**2) for center in (.02,.08,.15))
        self.assertEqual(len(diagnostic_peaks(density,grid,.05)),3)
        np.testing.assert_allclose(match_peaks([.02,.08],[.021,.079,.15],.005),[.021,.079])
        self.assertTrue(np.isnan(match_peaks([.02],[.15],.005)[0]))
        self.assertEqual(len(match_peaks([],[],.005)),0)
        # One-to-one assignment must retain every eligible match.
        matched=match_peaks([0.,.009],[.004,.014],.006)
        self.assertTrue(np.isfinite(matched).all())

    def test_zero_member_groups_are_disabled(self):
        def unexpected(*args):
            raise AssertionError("Disabled ensemble must not train")
        result=stability_ensemble(self.base,unexpected,self.case.noisy_spectrum,self.mask,0.,26,
                                  dict(ensemble_seed_members=0,ensemble_noise_members=0))
        self.assertEqual(result["groups"],{})

    def test_stable_refit_preserves_feature_and_mask_metadata(self):
        case=self.case
        full,held_prediction,(_,_,test)=fit_with_validation(
            case.forward_matrix,case.noisy_spectrum,case.local_field,seed=26,adam_steps=2,lbfgs_steps=0,
            hidden=6,depth=1,learning_rate=.001,smooth_weight=1e-7,tail_weight=0.,spline_weight=.01,
            spline_smoothing=0.,spline_points=25,pretrain_steps=0,refit_pretrain_steps=0,
            restarts=1,selection="stable",cv_folds=2,stability_samples=0,field=case.field,
            forward_builder=lambda field:build_forward_matrix(field,case.local_field),
            grid_forward_builder=build_forward_matrix,center_bound=0.,model_error=.1,
            mesh_check=False,refit_policy="consistent",
            diagnostics=dict(gradient_diagnostics=True,loss_balance="anneal",balance_interval=1,
                             ensemble_seed_members=1,ensemble_noise_members=1,ensemble_points=101))
        held=full.checkpoint["heldout_model"]
        np.testing.assert_array_equal(held["ensemble"]["mask"],~test)
        self.assertEqual(held["ensemble"]["source_points"],int((~test).sum()))
        self.assertEqual(full.checkpoint["ensemble"]["source_points"],len(case.field))
        self.assertEqual(held["gradient_diagnostics"]["final_objective"],"original_fixed_weights")
        self.assertTrue(np.isfinite(held_prediction).all())

    def test_every_user_configuration_parameter_has_inline_comment(self):
        path=Path(__file__).with_name("config.py")
        source=path.read_text(encoding="utf-8")
        lines=source.splitlines()
        tree=ast.parse(source)
        for node in tree.body:
            if isinstance(node,ast.ClassDef):
                for field in node.body:
                    if isinstance(field,ast.AnnAssign):
                        self.assertIn("#",lines[field.lineno-1],field.target.id)
            if isinstance(node,ast.Assign):
                for target in node.targets:
                    if isinstance(target,ast.Name) and target.id=="COMMON_DEFAULTS":
                        for key in node.value.keys:
                            self.assertIn("#",lines[key.lineno-1],key.value)


if __name__=="__main__":
    unittest.main()
