from __future__ import annotations

import ast
from dataclasses import asdict, replace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import lsq_linear
from scipy.integrate import quad

from .data import SPLINE_SMOOTHING_CANDIDATES, prepare_spline_spectrum, select_spline_smoothing
from .kernel import build_cell_integrated_matrix, build_forward_matrix, nmr_kernel, trapezoid_weights
from .model import DistributionNet
from .synthetic import make_case
from .tikhonov import _solve_diploma, diploma_penalty, solve_tikhonov_diploma
from .train import (ARCHITECTURE_CANDIDATES, CURVATURE_CANDIDATES,
                    LEARNING_RATE_CANDIDATES, LARMOR_FIELD, MODEL_VERSION,
                    SPLINE_WEIGHT_CANDIDATES, TAIL_CANDIDATES,
                    TrainingConfig, derivative_penalties, fit_with_validation, load_density,
                    positive_affine_projection, shape_metrics, split_spectrum, train_pinn)


class PhysicalInverseTests(unittest.TestCase):
    def test_v911_restart_rescues_underfit_path_without_temperature_rules(self):
        from .train import refit_restart_needed
        self.assertTrue(refit_restart_needed(.026**2,.003**2,4e-6))
        self.assertFalse(refit_restart_needed(.0029**2,.003**2,4e-6))
        self.assertTrue(refit_restart_needed(float('inf'),1.,0.))

    def test_v911_resolved_refit_uses_actual_grid_and_never_hidden_labels(self):
        from .train import quadrature_replay
        case=make_case('gaussian',911,n_field=31,n_local=20)
        kwargs=dict(seed=911,hidden=8,depth=1,coordinate='log',learning_rate=.001,
            adam_steps=0,lbfgs_steps=0,pretrain_steps=0,tail_weight=0.,spline_weight=.01,
            field=case.field,selection='stable',cv_folds=2,stability_samples=0,restarts=1,
            mesh_check=False,model_error=.002,center_bound=0.,smooth_weight=1e-5,
            curvature_method='autodiff',regularization_coordinate='log_mass',
            selection_rule='discrepancy',spectrum_curvature_weight=.01,reliability=True,
            refit_policy='resolved',noise_std=.001,grid_forward_builder=build_forward_matrix)
        def force_refinement(model,field,mask,builder,tolerance):
            old=model.checkpoint['local_field'];error=.1 if len(old)==20 else 0.
            fine=np.linspace(old[0],old[-1],39)
            return fine,dict(converged=True,initial_replay_difference=error,final_difference=0.,
                             tolerance=tolerance,history=[dict(points=len(old),reference_points=39,rms_difference=error)])
        with patch('pinn.train.quadrature_replay',side_effect=force_refinement), patch('pinn.train.train_pinn',wraps=train_pinn) as fits:
            first,pred,masks=fit_with_validation(case.forward_matrix,case.noisy_spectrum,case.local_field,**kwargs)
            changed=case.noisy_spectrum.copy();changed[masks[2]]+=.1
            second,pred_changed,_=fit_with_validation(case.forward_matrix,changed,case.local_field,**kwargs)
        self.assertTrue(first.checkpoint['resolution']['triggered'])
        for candidate in first.checkpoint['resolution']['candidates']:
            self.assertEqual(candidate['fidelity'],candidate['data_mse'])
        self.assertEqual(len(first.checkpoint['local_field']),153)
        self.assertEqual(len(first.distribution),153)
        np.testing.assert_allclose(pred,pred_changed,rtol=0.,atol=1e-13)
        held=first.checkpoint['heldout_model']
        np.testing.assert_array_equal(held['spline']['source_field'],case.field[~masks[2]])
        self.assertTrue(held['resolution']['triggered'])
        refined_lambdas={call.kwargs['config'].smooth_weight for call in fits.call_args_list
                         if len(call.args[2])==153}
        self.assertIn(1e-12,refined_lambdas)  # A coarse selected lambda is NOT a floor.

    def test_v911_different_lambdas_compare_common_fidelity_not_total_loss(self):
        from .train import resolved_path_selection
        rows=[dict(resolved=True,fidelity=1.,shape_curvature=100.,loss=.1),
              dict(resolved=True,fidelity=1.01,shape_curvature=2.,loss=100.),
              dict(resolved=False,fidelity=.9,shape_curvature=0.,loss=0.)]
        winner,decision=resolved_path_selection(rows,.02)
        self.assertEqual(winner,1)
        self.assertEqual(decision['eligible'],[0,1])
        self.assertEqual(resolved_path_selection(rows,0.)[0],0)
        self.assertEqual(resolved_path_selection(rows,0.,reference_fidelity=1.02)[0],1)
        with self.assertRaises(ValueError): resolved_path_selection(rows,0.,reference_fidelity=float('nan'))
        with self.assertRaises(ValueError): resolved_path_selection(rows,-1.)

    def test_v911_frozen_quadrature_replay_refines_without_observations(self):
        from .train import quadrature_replay
        grid=np.linspace(.001,.2,20);field=np.array([.7,.72,.74])
        result=SimpleNamespace(checkpoint={'local_field':grid},amplitude=1.,background=0.)
        mask=np.array([True,True,False])
        def build(b,g): return np.tile(trapezoid_weights(g),(len(b),1))
        with patch('pinn.train.checkpoint_density',side_effect=lambda cp,g:np.exp(-((g-.013)/.002)**2)):
            refined,check=quadrature_replay(result,field,mask,build,1e-6)
        self.assertGreater(len(refined),len(grid))
        self.assertTrue(check['converged'])
        self.assertLessEqual(check['final_difference'],1e-6)
        np.testing.assert_array_equal(grid,result.checkpoint['local_field'])

    def test_v910_cache_reads_completed_data_selected_config_and_seed(self):
        from .run_benchmark import cached_selection
        report="Статус: **завершён**\n| sample | MLP (2 x 32, tanh, log input, softplus output) | 1153 | .001 | 1e-8 | 0 | .1 |\n| sample | 2026 | 2028 | fresh_restart | details |\n"
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"report.md"
            path.write_text(report,encoding="utf-8")
            cfg=cached_selection(path)["sample"]
            self.assertEqual((cfg["depth"],cfg["hidden"],cfg["selected_seed"]),(2,32,2028))
            self.assertEqual(cfg["smooth_weight"],1e-8)
            self.assertEqual(cfg["spline_weight"],.1)
            path.write_text(report.replace("завершён","выполняется"),encoding="utf-8")
            with self.assertRaises(ValueError): cached_selection(path)

    def test_v910_refit_discrepancy_does_not_reward_spurious_extra_fit(self):
        from .train import noise_compatible_refit_selection
        rows=[dict(loss=2.25e-5,data_mse=9.6e-6,shape_curvature=1.6e6),
              dict(loss=2.33e-5,data_mse=1.07e-5,shape_curvature=7.9e4)]
        self.assertEqual(noise_compatible_refit_selection(rows,4e-6)[0],1)
        self.assertEqual(noise_compatible_refit_selection(rows,0.)[0],0)
        worse=dict(loss=1e-3,data_mse=1e-3,shape_curvature=1.)
        self.assertEqual(noise_compatible_refit_selection([*rows,worse],4e-6)[0],1)

    def test_v910_exact_spline_keeps_all_signed_knots_and_includes_their_coordinates(self):
        field=np.array([.5,.501,.51,.55,.725,.731,.9])
        values=np.array([-.01,.02,.01,.2,1.,.6,-.02])
        for count in (5,31,281):
            prior=prepare_spline_spectrum(field,values,np.ones(7,bool),count,0.,interpolate=True)
            np.testing.assert_array_equal(prior.source_intensity,values)
            np.testing.assert_array_equal(prior.smoothed_knots,values)
            np.testing.assert_allclose(prior.interpolator(field),values,atol=1e-15)
            self.assertTrue(np.isin(field,prior.field).all())
            self.assertEqual(len(prior.field),max(count,len(field)))
            self.assertAlmostEqual(prior.weights.sum(),1.)
            self.assertTrue((np.diff(prior.field)>0).all())
            self.assertTrue(np.isnan(prior.interpolator(.49)))
            self.assertEqual(prior.clipped_points,0)
        with self.assertRaises(ValueError):
            prepare_spline_spectrum(field,values,np.ones(7,bool),31,1.,interpolate=True)

    def test_v910_consistent_full_spline_and_separate_held_test_have_no_leak(self):
        case=make_case("gaussian",910,n_field=31,n_local=20)
        kwargs=dict(seed=910,hidden=8,depth=1,coordinate="log",learning_rate=.001,
            adam_steps=1,lbfgs_steps=0,pretrain_steps=0,tail_weight=0.,spline_weight=0.,field=case.field,
            selection="stable",cv_folds=2,stability_samples=0,restarts=1,mesh_check=False,
            model_error=.002,center_bound=0.,curvature_candidates=(1e-7,1e-5),
            curvature_method="autodiff",regularization_coordinate="log_mass",selection_rule="discrepancy",
            spectrum_curvature_weight=.01,reliability=True,full_regularization_grid=True,
            candidate_validation=True,continuation=True,refit_policy="consistent",full_spline_weight=.01)
        first,held,masks=fit_with_validation(case.forward_matrix,case.noisy_spectrum,case.local_field,**kwargs)
        full_prior=first.checkpoint["spline"]
        np.testing.assert_array_equal(full_prior["source_field"],case.field)
        np.testing.assert_allclose(full_prior["source_intensity"],case.noisy_spectrum)
        self.assertTrue(np.isin(case.field,full_prior["field"]).all())
        held_prior=first.checkpoint["heldout_model"]["spline"]
        np.testing.assert_array_equal(held_prior["source_field"],case.field[~masks[2]])
        self.assertEqual(first.config.spline_smoothing,0.)
        self.assertEqual(first.config.spline_weight,.01)
        path=first.checkpoint["refit_path"]
        self.assertEqual(path[-1]["lambda2"],first.config.smooth_weight)
        self.assertEqual([r["lambda2"] for r in path],sorted({r["lambda2"] for r in path},reverse=True))
        self.assertAlmostEqual(first.final_loss,self.objective_sum(first.checkpoint["loss_terms"]),places=12)
        changed=case.noisy_spectrum.copy();changed[masks[2]]+=10.
        _,other,_=fit_with_validation(case.forward_matrix,changed,case.local_field,**kwargs)
        np.testing.assert_array_equal(held,other)
        # Calibration follows each actual refit mask, not frozen original TRAIN.
        def calibration(field,target,grid,mask,*args,**options):
            return float(mask.sum())*1e-5,[]
        builder=lambda b,local,shift:build_forward_matrix(b,local,.72525+shift)
        with patch("pinn.train.calibrate_center",side_effect=calibration), patch("pinn.train.select_refit_center",
                side_effect=lambda field,target,grid,mask,cfg,builder,previous,proposed,*args:(proposed,[])):
            calibrated,_,_=fit_with_validation(case.forward_matrix,case.noisy_spectrum,case.local_field,
                **dict(kwargs,center_bound=.003,shift_forward_builder=builder))
        self.assertAlmostEqual(calibrated.config.field_shift,len(case.field)*1e-5)
        self.assertAlmostEqual(calibrated.checkpoint["heldout_model"]["config"]["field_shift"],int((~masks[2]).sum())*1e-5)

    def test_v910_center_proposal_cannot_override_a_better_current_inverse(self):
        from .train import select_refit_center
        field=np.linspace(.6,.8,9);grid=np.linspace(1e-6,.2,10)
        values=np.exp(-((field-.725)/.02)**2);mask=np.ones(9,bool)
        cfg=TrainingConfig(spline_points=31,regularization_coordinate="log_mass",spline_weight=.01)
        builder=lambda b,g,d:build_cell_integrated_matrix(b,g,.72525+d)
        for scores,expected in (((1.,2.),0.),((1.,.995),0.),((1.,.9),.0005)):
            with patch("pinn.train._initial_density",side_effect=[(None,scores[0]),(None,scores[1])]):
                chosen,rows=select_refit_center(field,values,grid,mask,cfg,builder,0.,.0005,.01,0.)
            self.assertEqual(chosen,expected)
            self.assertEqual(len(rows),2)

    def test_v99_validation_path_state_is_chosen_without_validation_labels(self):
        case=make_case("gaussian",99,n_field=31,n_local=20)
        kwargs=dict(seed=99,hidden=8,depth=1,coordinate="linear",learning_rate=.001,
            adam_steps=1,lbfgs_steps=0,pretrain_steps=0,tail_weight=0.,spline_weight=0.,field=case.field,
            selection="stable",cv_folds=2,stability_samples=0,restarts=1,mesh_check=False,
            model_error=.002,center_bound=0.,curvature_candidates=(1e-7,1e-5),
            curvature_method="autodiff",regularization_coordinate="log_mass",selection_rule="discrepancy",
            spectrum_curvature_weight=.01,reliability=True,full_regularization_grid=True,
            candidate_validation=True,continuation=True)
        first,_,masks=fit_with_validation(case.forward_matrix,case.noisy_spectrum,case.local_field,**kwargs)
        changed=case.noisy_spectrum.copy();changed[masks[1]]+=50.
        second,_,_=fit_with_validation(case.forward_matrix,changed,case.local_field,**kwargs)
        a=first.checkpoint["validation"]["candidate_validation"]
        b=second.checkpoint["validation"]["candidate_validation"]
        self.assertEqual([r["smooth_weight"] for r in a],[1e-5,1e-5,1e-7,1e-7])
        for left,right in zip(a,b):
            for key in ("train_mse","shape_curvature","kind","smooth_weight"):
                self.assertEqual(left[key],right[key])

    def test_v99_spectrum_contrasts_use_only_coordinates_and_kill_affine_functions(self):
        from .train import spectrum_contrast_matrix
        field=np.array([.5,.51,.55,.6,.62,.7])
        contrast=spectrum_contrast_matrix(field)
        np.testing.assert_allclose(contrast@np.ones(len(field)),0.,atol=2e-16)
        np.testing.assert_allclose(contrast@field,0.,atol=2e-16)
        np.testing.assert_allclose(np.sum(contrast**2,axis=1),1.,atol=2e-16)

    def test_v99_spectrum_curvature_objective_projection_and_test_independence(self):
        from .train import spectrum_contrast_matrix
        case=make_case("gaussian",99,n_field=31,n_local=20)
        mask,_,test=split_spectrum(31,99,case.field)
        cfg=TrainingConfig(hidden=8,depth=1,spectrum_curvature_weight=.01,curvature_method="autodiff",
            regularization_coordinate="log_mass",smooth_weight=1e-7,tail_weight=0.,
            adam_steps=3,lbfgs_steps=0,pretrain_steps=5)
        fit=train_pinn(case.forward_matrix,case.noisy_spectrum,case.local_field,config=cfg,train_mask=mask,seed=99,
                       field=case.field,forward_builder=lambda b:build_forward_matrix(b,case.local_field))
        changed=case.noisy_spectrum.copy();changed[test]+=100.
        other=train_pinn(case.forward_matrix,changed,case.local_field,config=cfg,train_mask=mask,seed=99,
                       field=case.field,forward_builder=lambda b:build_forward_matrix(b,case.local_field))
        np.testing.assert_array_equal(fit.distribution,other.distribution)
        contrast=spectrum_contrast_matrix(case.field)
        expected=cfg.spectrum_curvature_weight*np.mean((contrast@fit.spectrum)**2)
        self.assertAlmostEqual(fit.checkpoint["loss_terms"]["weighted_spectrum_curvature"],expected,places=14)
        self.assertAlmostEqual(fit.final_loss,self.objective_sum(fit.checkpoint["loss_terms"]),places=14)
        signal=case.forward_matrix@fit.distribution
        penalty=fit.checkpoint["loss_terms"]["weighted_curvature"]/max(fit.amplitude**2,1e-30)
        ridge=penalty+cfg.spectrum_curvature_weight*np.mean((contrast@signal)**2)
        design=np.vstack((np.c_[signal[mask],np.ones(mask.sum())]/np.sqrt(mask.sum()),[np.sqrt(ridge),0.]))
        target=np.r_[case.noisy_spectrum[mask]/np.sqrt(mask.sum()),0.]
        optimum=lsq_linear(design,target,bounds=(0.,np.inf),method="bvls",tol=1e-14)
        np.testing.assert_allclose([fit.amplitude,fit.background],optimum.x,rtol=1e-10,atol=1e-12)

    def test_v99_known_noise_enters_center_compatibility_without_test_labels(self):
        case=make_case("gaussian",99,n_field=31,n_local=20)
        with patch("pinn.train.calibrate_center",return_value=(0.,[])) as calibration:
            fitted,_,_=fit_with_validation(case.forward_matrix,case.noisy_spectrum,case.local_field,
                seed=99,hidden=8,depth=1,coordinate="linear",adam_steps=0,lbfgs_steps=0,pretrain_steps=0,
                smooth_weight=1e-7,tail_weight=0.,spline_weight=0.,field=case.field,
                selection="stable",cv_folds=2,stability_samples=0,restarts=1,mesh_check=False,
                noise_std=.005,model_error=.002,center_bound=.003,center_mode="compatible",
                shift_forward_builder=lambda b,g,d:build_forward_matrix(b,g,LARMOR_FIELD+d),
                curvature_method="autodiff",selection_rule="discrepancy",reliability=True)
        scale=fitted.checkpoint["validation"]["training_scale"]
        self.assertTrue(calibration.call_count)
        for call in calibration.call_args_list:
            self.assertAlmostEqual(call.kwargs["model_variance"],max(.002**2,(.005/scale)**2),places=14)

    def test_v99_log_mass_penalty_uses_probability_jacobian(self):
        from .train import continuous_curvature
        class ConstantLogDensity(torch.nn.Module):
            def __init__(self):
                super().__init__();self.anchor=torch.nn.Parameter(torch.zeros((),dtype=torch.float64))
            def forward(self,z):
                x=(z.squeeze(-1)+1)/2
                return self.anchor.exp()/(np.log(21)*(.05+x)*x*(1-x)**2)
        model=ConstantLogDensity()
        cfg=TrainingConfig(coordinate="linear",regularization_coordinate="log_mass",dense_points=81)
        value,raw=continuous_curvature(model,torch.tensor(1.,dtype=torch.float64),1.,cfg,np.ones(79))
        # Undoing the endpoint taper loses a few digits near Gauss endpoints.
        self.assertLess(float(value.detach()),1e-8)
        physical,_=continuous_curvature(model,torch.tensor(1.,dtype=torch.float64),1.,
                                       replace(cfg,regularization_coordinate="physical"),np.ones(79))
        self.assertGreater(float(physical.detach()),1.)

    def test_v99_full_lambda_refinement_cannot_drop_a_strong_candidate(self):
        from .train import regularization_refinement_indices
        rows=[dict(hidden=32,depth=2,coordinate="log",learning_rate=.001,smooth_weight=lam,
                   fit_mse=float(i+1)) for i,lam in enumerate((1e-12,1e-10,1e-8,1e-6,1e-4))]
        self.assertEqual(regularization_refinement_indices(rows,True),list(range(5)))
        self.assertEqual(len(regularization_refinement_indices(rows)),3)

    def test_v99_new_spectra_preserve_existing_seed_offsets(self):
        from .synthetic import all_cases
        cases=all_cases(2026)
        self.assertEqual([case.name for case in cases[:7]],
                         ["gaussian","lorentzian","mixture","double_gaussian","edge_peak","step","delta"])
        for i,case in enumerate(cases[:7]):
            np.testing.assert_array_equal(case.noisy_spectrum,make_case(case.name,2026+i).noisy_spectrum)
        from .run_benchmark import distribution_features
        self.assertEqual(distribution_features(cases[7].distribution,cases[7].local_field)["peak_count"],3)
        self.assertEqual(distribution_features(cases[8].distribution,cases[8].local_field)["peak_count"],2)

    def test_v99_tv2_is_smooth_and_does_not_bound_peak_count(self):
        from .train import curvature_energy
        z=torch.tensor([-100.,-1.,0.,1.,100.],dtype=torch.float64,requires_grad=True)
        cfg=TrainingConfig(curvature_penalty="tv2")
        value=curvature_energy(z,cfg)
        np.testing.assert_allclose(value.detach(),np.sqrt(z.detach().numpy()**2+1)-1,rtol=1e-14,atol=1e-14)
        value.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertAlmostEqual(float(z.grad[2]),0.)
        self.assertFalse(hasattr(DistributionNet(),"shape_modes"))

    def test_v99_tv2_train_only_checkpoint_and_objective(self):
        case=make_case("double_gaussian",99,n_field=31,n_local=25)
        mask,_,test=split_spectrum(31,99,case.field)
        cfg=TrainingConfig(hidden=8,depth=1,curvature_penalty="tv2",curvature_method="autodiff",
            smooth_weight=1e-5,tail_weight=0.,adam_steps=3,lbfgs_steps=0,pretrain_steps=5,dense_points=41)
        fit=train_pinn(case.forward_matrix,case.noisy_spectrum,case.local_field,config=cfg,train_mask=mask,seed=99)
        changed=case.noisy_spectrum.copy();changed[test]+=100.
        other=train_pinn(case.forward_matrix,changed,case.local_field,config=cfg,train_mask=mask,seed=99)
        np.testing.assert_array_equal(fit.distribution,other.distribution)
        self.assertAlmostEqual(fit.final_loss,self.objective_sum(fit.checkpoint["loss_terms"]),places=12)
        self.assertEqual(fit.checkpoint["regularization"]["penalty"],"tv2")
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"tv2.pt";fit.save(path)
            _,restored,_,_=load_density(path)
            np.testing.assert_allclose(restored,fit.distribution,rtol=1e-12)

    def test_v94_cv_calibration_does_not_force_resubstitution_overfit(self):
        from .train import smooth_selection
        rows=[dict(train_mse=1e-8,fit_mse=.02,shape_curvature=100.,train_points=50),
              dict(train_mse=.003,fit_mse=.004,shape_curvature=10.,train_points=50),
              dict(train_mse=.01,fit_mse=.015,shape_curvature=1.,train_points=50)]
        old,_=smooth_selection(rows,noise_variance=1e-6,model_variance=1e-6)
        new,decision=smooth_selection(rows,noise_variance=1e-6,model_variance=1e-6,train_fit_floor=.004)
        self.assertEqual(old,0)
        self.assertEqual(new,1)
        self.assertEqual(decision["train_fit_floor"],.004)
        self.assertLess(decision["fit_threshold"],.00401)

    def test_v94_exp_stable_selection_has_no_outer_test_leak(self):
        case=make_case("gaussian",9494,n_field=31,n_local=20)
        kwargs=dict(seed=94,adam_steps=1,lbfgs_steps=0,pretrain_steps=0,hidden=8,depth=1,
            output="exp",learning_rate=.001,tail_weight=0.,spline_weight=None,spline_points=21,
            field=case.field,selection="stable",cv_folds=2,stability_samples=0,restarts=1,
            mesh_check=False,curvature_method="autodiff",model_error=.002,center_bound=0.,
            curvature_candidates=(1e-12,1e-8),continuation=True,candidate_validation=True,reliability=True,
            curvature_penalty="l2",regularization_coordinate="log_mass",full_regularization_grid=True,
            selection_rule="discrepancy",spectrum_curvature_weight=.01)
        first,held,masks=fit_with_validation(case.forward_matrix,case.noisy_spectrum,case.local_field,**kwargs)
        changed=case.noisy_spectrum.copy();changed[masks[2]]+=50.
        second,other,_=fit_with_validation(case.forward_matrix,changed,case.local_field,**kwargs)
        np.testing.assert_array_equal(held,other)
        self.assertEqual(first.checkpoint["validation"]["chosen"],second.checkpoint["validation"]["chosen"])

    def test_v94_quadratic_curvature_scaling_explains_narrow_peak_bias(self):
        grid=np.linspace(-1,1,20001)
        energies=[]
        for width in (.04,.08):
            density=np.exp(-.5*(grid/width)**2)/(np.sqrt(2*np.pi)*width)
            second=((grid/width)**2-1)*density/width**2
            energies.append(float((second**2)@trapezoid_weights(grid)))
        self.assertAlmostEqual(energies[0]/energies[1],2.**5,places=10)

    def test_v94_exp_output_is_positive_and_batch_independent(self):
        torch.manual_seed(94)
        model=DistributionNet(hidden=8,depth=2,output="exp").double()
        x=torch.linspace(0,1,31,dtype=torch.float64)[:,None]
        y=model(x)
        self.assertTrue(torch.all(y>0))
        np.testing.assert_allclose(model(x[::3]).detach(),y[::3].detach(),rtol=1e-14)
        with torch.no_grad():
            model.network[-1].bias.add_(100.)
        np.testing.assert_allclose(model(x).detach(),y.detach(),rtol=1e-13)

    def test_v94_exp_has_continuous_second_derivative_and_weight_gradients(self):
        model=DistributionNet(hidden=8,depth=2,output="exp").double()
        x=torch.linspace(.01,.99,23,dtype=torch.float64)[:,None].requires_grad_(True)
        value=model(x)
        d1=torch.autograd.grad(value.sum(),x,create_graph=True)[0]
        d2=torch.autograd.grad(d1.sum(),x,create_graph=True)[0]
        d2.square().mean().backward()
        self.assertTrue(torch.isfinite(d2).all())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_v94_exp_checkpoint_and_test_labels_are_independent(self):
        case=make_case("delta",94,n_field=31,n_local=20)
        mask,_,test=split_spectrum(31,94,case.field)
        cfg=TrainingConfig(hidden=8,depth=1,output="exp",adam_steps=3,lbfgs_steps=0,
            pretrain_steps=0,smooth_weight=1e-10,tail_weight=0.,curvature_method="autodiff",dense_points=21)
        first=train_pinn(case.forward_matrix,case.noisy_spectrum,case.local_field,
            config=cfg,train_mask=mask,seed=94)
        changed=case.noisy_spectrum.copy();changed[test]+=100.
        second=train_pinn(case.forward_matrix,changed,case.local_field,config=cfg,train_mask=mask,seed=94)
        np.testing.assert_array_equal(first.distribution,second.distribution)
        from .train import checkpoint_density
        np.testing.assert_allclose(checkpoint_density(first.checkpoint,case.local_field),first.distribution,rtol=1e-12)
        self.assertFalse(first.config.adaptive_curvature)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"exp.pt"
            first.save(path)
            _,restored,_,_=load_density(path)
            np.testing.assert_allclose(restored,first.distribution,rtol=1e-12)

    def test_v92_one_policy_defaults_and_no_temperature_switches(self):
        import argparse
        from . import benchmark_real
        from .run_benchmark import add_training_arguments
        parser=argparse.ArgumentParser(); add_training_arguments(parser)
        args=parser.parse_args([])
        self.assertEqual((args.hidden,args.depth,args.coordinate),(None,None,"auto"))
        self.assertEqual(args.model_error,.002)
        self.assertEqual(args.center_mode,"compatible")
        self.assertTrue(args.continuation)
        self.assertTrue(args.candidate_validation)
        self.assertFalse(hasattr(benchmark_real,"temperature_arguments"))
        self.assertFalse(hasattr(args,"preserve_through"))
        self.assertFalse(hasattr(args,"warm_coordinate"))

    def test_v92_explicit_curvature_override_is_shared(self):
        import argparse
        from .run_benchmark import add_training_arguments
        parser=argparse.ArgumentParser(); add_training_arguments(parser)
        fixed=parser.parse_args(["--smooth-weight","1e-5"])
        self.assertEqual(fixed.smooth_weight,1e-5)
        self.assertIsNone(fixed.curvature_candidates)
        custom=parser.parse_args(["--curvature-candidates","1e-7","1e-6"])
        self.assertEqual(custom.curvature_candidates,[1e-7,1e-6])

    def test_v91_custom_grid_and_nominal_center_have_no_test_leak(self):
        from .train import STABLE_CURVATURE_CANDIDATES
        case=make_case("gaussian",943,n_field=31,n_local=20)
        builder=lambda b:build_cell_integrated_matrix(b,case.local_field)
        matrix=builder(case.field)
        kwargs=dict(seed=43,adam_steps=1,lbfgs_steps=0,pretrain_steps=0,hidden=8,depth=1,
            learning_rate=.001,tail_weight=0.,spline_weight=.01,spline_points=21,
            field=case.field,selection="stable",cv_folds=2,stability_samples=0,restarts=1,
            mesh_check=False,curvature_method="autodiff",model_error=.02,center_bound=0.,
            forward_builder=builder,curvature_candidates=(1e-9,1e-7),center_mode="compatible",
            continuation=True,candidate_validation=True)
        first,held,masks=fit_with_validation(matrix,case.noisy_spectrum,case.local_field,**kwargs)
        changed=case.noisy_spectrum.copy(); changed[masks[2]]+=50
        second,other,_=fit_with_validation(matrix,changed,case.local_field,**kwargs)
        np.testing.assert_array_equal(held,other)
        self.assertEqual(first.config.field_shift,0.)
        self.assertEqual(first.checkpoint["validation"]["chosen"],second.checkpoint["validation"]["chosen"])
        self.assertEqual(first.checkpoint["validation"]["search_grids"][0]["curvature_candidates"],(1e-9,1e-7))
        self.assertEqual(STABLE_CURVATURE_CANDIDATES,(1e-5,1e-4,1e-3,1e-2,1e-1))
        self.assertTrue(first.checkpoint["validation"]["candidate_validation"])

    def test_v91_invalid_custom_curvature_grids_are_rejected(self):
        case=make_case("gaussian",945,n_field=31,n_local=20)
        for values in ((),(0.,),(-1e-5,),(np.nan,),(np.inf,),(1e-7,1e-7)):
            with self.subTest(values=values),self.assertRaises(ValueError):
                fit_with_validation(case.forward_matrix,case.noisy_spectrum,case.local_field,
                    seed=45,adam_steps=0,lbfgs_steps=0,selection="stable",curvature_candidates=values)
        with self.assertRaises(ValueError):
            fit_with_validation(case.forward_matrix,case.noisy_spectrum,case.local_field,
                seed=45,adam_steps=0,lbfgs_steps=0,selection="stable",smooth_weight=1e-5,
                curvature_candidates=(1e-7,))

    def test_diploma_kernel_area_and_second_moment_sum_rules(self):
        # These analytic identities can diagnose future operator extensions.
        # They are ALREADY consequences of the hard integral, not new information.
        bl=LARMOR_FIELD
        for b in (.005,.05,.15):
            kernel=lambda B:float(nmr_kernel(np.array([B]),np.array([b]),bl)[0,0])
            self.assertAlmostEqual(quad(kernel,bl-b,bl+b)[0],4.,places=11)
            self.assertAlmostEqual(quad(lambda B:B**2*kernel(B),bl-b,bl+b)[0],
                                   4*(bl**2-b**2/3),places=11)

    def test_v94_defaults_restore_uniform_regularization_and_use_one_log_density(self):
        import argparse
        from .train import STABLE_CURVATURE_CANDIDATES
        from .run_benchmark import add_training_arguments
        np.testing.assert_allclose(STABLE_CURVATURE_CANDIDATES,(1e-5,1e-4,1e-3,1e-2,1e-1))
        parser=argparse.ArgumentParser(); add_training_arguments(parser)
        args=parser.parse_args([])
        self.assertEqual((args.hidden,args.depth,args.coordinate,args.learning_rate),(None,None,"auto",.001))
        self.assertEqual(args.curvature_method,"autodiff")
        self.assertFalse(args.adaptive_curvature)
        self.assertEqual(args.output_activation,"softplus")
        self.assertFalse(args.cv_discrepancy)
        self.assertTrue(args.reliability)
        self.assertIsNone(args.spline_weight)
        from .run_benchmark import validate_arguments
        from .train import LOG_MASS_CURVATURE_CANDIDATES
        validate_arguments(parser,args)
        self.assertEqual(tuple(args.curvature_candidates),LOG_MASS_CURVATURE_CANDIDATES)
        self.assertEqual(args.curvature_penalty,"l2")
        self.assertEqual(args.regularization_coordinate,"log_mass")
        self.assertTrue(args.full_regularization_grid)
        self.assertEqual(args.tail_weight,0.)
        self.assertEqual(args.center_bound,.003)

    def test_v92_nominal_feasibility_is_train_only_and_does_not_invent_shift(self):
        from .train import calibrate_center,nominal_fit_floor
        grid=np.linspace(1e-6,.2,25);field=np.linspace(.51,.95,51)
        x=(grid-grid[0])/np.ptp(grid);density=x*(1-x)**2
        builder=lambda b,g,d:build_cell_integrated_matrix(b,g,.72525+d)
        matrix=builder(field,grid,0.)
        target=matrix@density+.001
        training,_,_=split_spectrum(len(field),53,field)
        floor=nominal_fit_floor(matrix,target,training)
        self.assertLess(floor,1e-18)
        result=calibrate_center(field,target,grid,training,builder,.003,.0015,.005**2,
                                mode="compatible",model_variance=.002**2)
        self.assertEqual(result[0],0.)
        changed=target.copy();changed[~training]+=100
        self.assertEqual(result,calibrate_center(field,changed,grid,training,builder,.003,.0015,.005**2,
                                               mode="compatible",model_variance=.002**2))
        self.assertLessEqual(result[1][0]["nominal_mse"],result[1][0]["compatibility_threshold"])

    def test_v92_large_noise_does_not_relax_nominal_center_tolerance(self):
        from .train import calibrate_center
        grid=np.linspace(1e-6,.2,25);field=np.linspace(.51,.95,51)
        training,_,_=split_spectrum(len(field),53,field)
        builder=lambda b,g,d:build_cell_integrated_matrix(b,g,.72525+d)
        target=np.ones(len(field))
        # 0.003 TRAIN error exceeds the fixed 0.002 tolerance even when MAD
        # estimates 0.01 noise. It must trigger the common shift/pilot search.
        with patch("pinn.train.nominal_fit_floor",return_value=.003**2), \
             patch("pinn.train._initial_density",return_value=np.ones(70)):
            _,rows=calibrate_center(field,target,grid,training,builder,.003,.0015,.01**2,
                                    mode="compatible",model_variance=.002**2)
        self.assertEqual(len(rows),13*5)
        self.assertTrue(all(r["compatibility_threshold"]==.002**2 for r in rows))
        from .train import CENTER_CURVATURE_CANDIDATES
        self.assertEqual({r["pilot_weight"] for r in rows},set(CENTER_CURVATURE_CANDIDATES))

    def test_v9_continuous_curvature_matches_analytic_taper_and_log_chain_rule(self):
        from .train import continuous_curvature
        class Constant(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.level=torch.nn.Parameter(torch.tensor(1.,dtype=torch.float64))
            def forward(self,x):
                return x[:,0]*0+self.level
        for coordinate in ("linear","log"):
            cfg=TrainingConfig(coordinate=coordinate,dense_points=161)
            model=Constant()
            value,raw=continuous_curvature(model,torch.tensor(.2/12,dtype=torch.float64),.2,cfg,np.ones(159))
            self.assertAlmostEqual(float(raw.detach()),576.,delta=.15)
            self.assertAlmostEqual(float(value.detach()),float(raw.detach()),places=12)
            value.backward()
            self.assertTrue(torch.isfinite(model.level.grad))

    def test_v9_off_grid_autodiff_detects_oscillation_invisible_to_node_differences(self):
        from .train import continuous_curvature,curvature_sites
        class Oscillation(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.level=torch.nn.Parameter(torch.tensor(.25,dtype=torch.float64))
            def forward(self,z):
                x=(z[:,0]+1)/2
                return 2+self.level*torch.sin(2*np.pi*280*x)
        cfg=TrainingConfig(dense_points=281)
        model=Oscillation(); x=torch.linspace(0,1,281,dtype=torch.float64)
        q=model((2*x-1)[:,None])*x*(1-x)**2
        normalizer=(q*torch.as_tensor(trapezoid_weights(x.numpy()),dtype=torch.float64)).sum()
        q=q/normalizer
        node_energy=float(((torch.diff(q,n=2)*280**2)**2).mean().detach())
        value,_=continuous_curvature(model,normalizer,1.,cfg,np.ones(279))
        self.assertGreater(float(value.detach()),node_energy*1e6)
        sites,weights=curvature_sites(280)
        self.assertEqual(len(sites),560)
        self.assertAlmostEqual(float(weights.sum()),1.,places=12)
        self.assertTrue(np.all((sites>0)&(sites<1)))

    def test_v9_model_discrepancy_allows_smoother_without_readding_observation_noise(self):
        from .train import smooth_selection
        rows=[dict(fit_mse=.001,fit_se=0.,train_mse=.0001,train_se=0.,train_points=30,
                   fit_points=20,stability=0.,shape_curvature=100),
              dict(fit_mse=.0013,fit_se=0.,train_mse=.0004,train_se=0.,train_points=30,
                   fit_points=20,stability=0.,shape_curvature=1)]
        self.assertEqual(smooth_selection(rows,noise_variance=.0001)[0],0)
        winner,decision=smooth_selection(rows,noise_variance=.0001,model_variance=.0004)
        self.assertEqual(winner,1)
        self.assertAlmostEqual(decision["fit_threshold"],.0014,places=12)

    def test_v9_center_calibration_uses_only_its_training_mask(self):
        from .train import calibrate_center
        case=make_case("gaussian",913,n_field=31,n_local=25)
        training,_,test=split_spectrum(len(case.field),38,case.field)
        builder=lambda b,g,s:build_cell_integrated_matrix(b,g,.72525+s)
        first=calibrate_center(case.field,case.noisy_spectrum,case.local_field,training,builder,.003,.0015,.005**2)
        changed=case.noisy_spectrum.copy(); changed[~training]+=100
        second=calibrate_center(case.field,changed,case.local_field,training,builder,.003,.0015,.005**2)
        self.assertEqual(first,second)
        self.assertLessEqual(abs(first[0]),.003)
        self.assertEqual(len(first[1]),13)
        for row in first[1]:
            self.assertAlmostEqual(row["score"],row["cv_mse"]+row["prior"],places=12)

    def test_v9_shifted_held_prediction_and_center_prior_have_no_test_leak(self):
        case=make_case("edge_peak",915,n_field=31,n_local=20)
        builder=lambda b,g,s:build_cell_integrated_matrix(b,g,.72525+s)
        matrix=builder(case.field,case.local_field,0.)
        kwargs=dict(seed=39,adam_steps=1,lbfgs_steps=0,pretrain_steps=0,hidden=8,depth=1,
            learning_rate=.001,smooth_weight=1e-5,tail_weight=0.,spline_weight=.01,spline_points=21,
            field=case.field,selection="stable",cv_folds=2,stability_samples=0,restarts=1,
            mesh_check=False,curvature_method="autodiff",model_error=.02,center_bound=.003,
            shift_forward_builder=builder,noise_std=.005,
            forward_builder=lambda b:builder(b,case.local_field,0.))
        first,held,masks=fit_with_validation(matrix,case.noisy_spectrum,case.local_field,**kwargs)
        changed=case.noisy_spectrum.copy(); changed[masks[2]]+=50
        second,other,_=fit_with_validation(matrix,changed,case.local_field,**kwargs)
        np.testing.assert_array_equal(held,other)
        self.assertEqual(first.checkpoint["validation"]["center_candidates"],second.checkpoint["validation"]["center_candidates"])
        checkpoint=first.checkpoint["heldout_model"]
        self.assertEqual(checkpoint["config"]["field_shift"],first.config.field_shift)
        from .train import checkpoint_density
        physical=checkpoint["amplitude"]*(builder(case.field,case.local_field,first.config.field_shift)@
                 checkpoint_density(checkpoint,case.local_field))+checkpoint["background"]
        np.testing.assert_allclose(physical,held,rtol=1e-12,atol=1e-12)
        expected=checkpoint["config"]["center_prior_weight"]*(first.config.field_shift/.0015)**2
        self.assertAlmostEqual(checkpoint["loss_terms"]["weighted_center"],expected,places=12)

    def test_v8_radial_cv_covers_train_once_and_holds_center(self):
        from .train import radial_cv_masks
        field = np.linspace(.65,.8,35)
        training,validation,test = split_spectrum(len(field),2026,field)
        folds = radial_cv_masks(field,training,3)
        counted = np.zeros(len(field),int)
        for learn,held in folds:
            self.assertFalse(np.any(learn&held))
            self.assertFalse(np.any((learn|held)&(validation|test)))
            np.testing.assert_array_equal(learn|held,training)
            counted += held
        np.testing.assert_array_equal(counted,training.astype(int))
        closest = np.flatnonzero(training)[np.argmin(abs(field[training]-.72525))]
        self.assertTrue(any(held[closest] for _,held in folds))
        with self.assertRaises(ValueError):
            radial_cv_masks(field,training,1)

    def test_v8_selection_keeps_smooth_noise_compatible_stable_model(self):
        from .train import smooth_selection
        rows = [dict(fit_mse=.01,fit_se=.002,stability=.02,shape_curvature=100,parameters=100),
                dict(fit_mse=.011,fit_se=0.,stability=.02,shape_curvature=5,parameters=100),
                dict(fit_mse=.012,fit_se=0.,stability=.2,shape_curvature=1,parameters=100),
                dict(fit_mse=.05,fit_se=0.,stability=0.,shape_curvature=0.,parameters=100)]
        winner,decision = smooth_selection(rows,resolution=.001)
        self.assertEqual(winner,1)
        self.assertEqual(decision["fit_eligible"],[0,1,2])
        self.assertEqual(decision["stable_eligible"],[0,1])
        self.assertEqual(smooth_selection(rows,noise_variance=.001,resolution=.001)[0],1)

    def test_v8_inverse_initializer_clips_only_active_set_roundoff(self):
        from .train import _initial_density
        grid = np.linspace(1e-6,.2,8)
        matrix = np.ones((10,8))
        small = np.r_[-1e-16,np.ones(5),0.]
        with patch("scipy.optimize.lsq_linear",return_value=SimpleNamespace(success=True,x=small)):
            values = _initial_density(matrix,np.ones(10),grid,np.ones(10,dtype=bool),TrainingConfig(smooth_weight=0.))
        self.assertTrue(np.all(values>=0))
        self.assertAlmostEqual(values@(trapezoid_weights(grid)/np.ptp(grid)),1.,places=12)
        with patch("scipy.optimize.lsq_linear",return_value=SimpleNamespace(success=True,x=np.r_[-.1,np.ones(5),0.])):
            with self.assertRaises(RuntimeError):
                _initial_density(matrix,np.ones(10),grid,np.ones(10,dtype=bool),TrainingConfig(smooth_weight=0.))

    def test_v81_train_compatibility_prevents_selection_of_biased_smoother(self):
        from .train import smooth_selection
        rows = [dict(fit_mse=.03,fit_se=.001,train_mse=.001,train_se=.0001,train_points=40,
                     fit_points=20,stability=.01,shape_curvature=100),
                dict(fit_mse=.02,fit_se=.001,train_mse=.01,train_se=.001,train_points=40,
                     fit_points=20,stability=0.,shape_curvature=1)]
        index,decision = smooth_selection(rows,noise_variance=.001)
        self.assertEqual(index,0)
        self.assertEqual(decision["train_eligible"],[0])
        self.assertTrue(decision["noise_fit_available"])

    def test_v81_noise_is_not_added_twice_to_noisy_cv_mse(self):
        from .train import smooth_selection
        rows = [dict(fit_mse=.008,fit_se=.001,fit_points=50,shape_curvature=10,stability=0.),
                dict(fit_mse=.015,fit_se=0.,fit_points=50,shape_curvature=1,stability=0.)]
        index,decision = smooth_selection(rows,noise_variance=.01)
        self.assertEqual(index,0)
        self.assertAlmostEqual(decision["fit_threshold"],.012,places=12)

    def test_v81_known_noise_is_metadata_not_test_or_clean_target(self):
        case = make_case("gaussian",335,n_field=31,n_local=20)
        model,_,_ = fit_with_validation(case.forward_matrix,case.noisy_spectrum,case.local_field,
            seed=73,adam_steps=1,lbfgs_steps=0,pretrain_steps=0,hidden=8,depth=1,learning_rate=.003,
            smooth_weight=1e-7,tail_weight=.001,spline_weight=.01,spline_points=21,field=case.field,
            selection="stable",cv_folds=2,stability_samples=0,restarts=1,mesh_check=False,noise_std=.005)
        self.assertEqual(model.checkpoint["validation"]["noise_std"],.005)
        self.assertEqual(model.checkpoint["validation"]["noise_source"],"provided_measurement_metadata")

    def test_v81_stable_defaults_have_dense_physical_guard(self):
        import argparse
        from .train import STABLE_SPLINE_WEIGHT_CANDIDATES
        from .run_benchmark import add_training_arguments
        parser=argparse.ArgumentParser()
        add_training_arguments(parser)
        args=parser.parse_args([])
        self.assertEqual(args.selection,"stable")
        self.assertEqual(STABLE_SPLINE_WEIGHT_CANDIDATES,(0.,.01,.1))
        self.assertIsNone(args.measurement_noise)

    def test_v8_adaptive_pilot_weights_are_frozen_bounded_and_train_only(self):
        from .train import local_curvature_weights
        case = make_case("edge_peak",329,n_field=35,n_local=25)
        training,_,_ = split_spectrum(len(case.field),91,case.field)
        cfg = TrainingConfig(dense_points=41,adaptive_curvature=True,adaptive_floor=.3)
        first = local_curvature_weights(case.forward_matrix,case.noisy_spectrum,case.local_field,training,cfg)
        changed = case.noisy_spectrum.copy(); changed[~training] = 1000
        second = local_curvature_weights(case.forward_matrix,changed,case.local_field,training,cfg)
        np.testing.assert_array_equal(first,second)
        self.assertGreaterEqual(first.min(),.3-1e-14)
        self.assertLessEqual(first.max(),1.)
        self.assertLess(first.min(),1.)
        np.testing.assert_array_equal(local_curvature_weights(case.forward_matrix,changed,case.local_field,
            training,replace(cfg,adaptive_curvature=False)),np.ones(39))

    def test_v8_actual_local_curvature_and_affine_objective(self):
        case = make_case("gaussian",39,n_field=31,n_local=25)
        training,_,_ = split_spectrum(len(case.field),42,case.field)
        cfg = TrainingConfig(hidden=8,depth=1,dense_points=41,adaptive_curvature=True,
                             adam_steps=3,lbfgs_steps=0,pretrain_steps=0,smooth_weight=1e-7,
                             spline_weight=.01,spline_points=31,spline_smoothing=0.)
        fit = train_pinn(case.forward_matrix,case.noisy_spectrum,case.local_field,config=cfg,
                         field=case.field,train_mask=training)
        q = fit.dense_distribution*np.ptp(case.local_field)
        d2 = np.diff(q,n=2)*(cfg.dense_points-1)**2
        regularization = fit.checkpoint["regularization"]
        weighted = np.mean(regularization["weights"]*d2**2)
        self.assertAlmostEqual(fit.roughness,weighted,places=10)
        self.assertAlmostEqual(regularization["unweighted_curvature"],np.mean(d2**2),places=10)
        terms = fit.checkpoint["loss_terms"]
        self.assertAlmostEqual(terms["weighted_curvature"],cfg.smooth_weight*fit.amplitude**2*weighted,places=12)
        self.assertAlmostEqual(fit.final_loss,self.objective_sum(terms),places=12)
        self.assertNotIn("signal_state_dict",fit.checkpoint)

    def test_v8_wasserstein_and_shape_metrics_have_correct_units(self):
        from .train import density_wasserstein, density_cdf
        from .run_benchmark import distribution_features
        grid = np.linspace(0.,.2,1001)
        first = np.exp(-.5*((grid-.06)/.005)**2)
        second = np.exp(-.5*((grid-.08)/.005)**2)
        self.assertAlmostEqual(density_wasserstein(first,second,grid),.02,places=6)
        self.assertAlmostEqual(density_wasserstein(first,first*100,grid),0.,places=12)
        cdf = density_cdf(first,grid)
        self.assertAlmostEqual(cdf[-1],1.,places=12)
        self.assertTrue(np.all(np.diff(cdf)>=0))
        features = distribution_features(first,grid)
        self.assertEqual(features["peak_count"],1)
        self.assertAlmostEqual(features["peak_position"],.06,places=10)
        self.assertAlmostEqual(features["peak_width"],2*np.sqrt(2*np.log(2))*.005,places=5)

    def test_v8_stable_selection_and_held_fit_do_not_read_test_intensities(self):
        case = make_case("gaussian",321,n_field=31,n_local=20)
        kwargs = dict(seed=71,adam_steps=3,lbfgs_steps=0,pretrain_steps=0,hidden=8,depth=1,
                      learning_rate=.003,smooth_weight=1e-7,tail_weight=.001,spline_weight=.01,
                      spline_points=21,field=case.field,selection="stable",cv_folds=2,
                      stability_samples=1,restarts=1,mesh_check=False)
        first,held,masks = fit_with_validation(case.forward_matrix,case.noisy_spectrum,case.local_field,**kwargs)
        altered = case.noisy_spectrum.copy(); altered[masks[2]] += 50
        second,other,_ = fit_with_validation(case.forward_matrix,altered,case.local_field,**kwargs)
        np.testing.assert_array_equal(held,other)
        for key in ("chosen","noise_std","selection_candidates","stability_candidates","selection_decision"):
            self.assertEqual(first.checkpoint["validation"][key],second.checkpoint["validation"][key])
        np.testing.assert_array_equal(first.checkpoint["validation"]["sensitivity"]["profiles"],
                                      second.checkpoint["validation"]["sensitivity"]["profiles"])
        held_checkpoint = first.checkpoint["heldout_model"]
        from .train import checkpoint_density
        density = checkpoint_density(held_checkpoint,case.local_field)
        physical = held_checkpoint["amplitude"]*(case.forward_matrix@density)+held_checkpoint["background"]
        np.testing.assert_allclose(physical,held,atol=1e-12,rtol=1e-12)
        expected = float(np.mean((physical[~masks[2]]-case.noisy_spectrum[~masks[2]])**2))
        self.assertAlmostEqual(held_checkpoint["loss_terms"]["physical_mse"],expected,places=12)
        self.assertAlmostEqual(self.objective_sum(held_checkpoint["loss_terms"]),
                              next(r["loss"] for r in held_checkpoint["refit_selection"]
                                   if r["kind"] == held_checkpoint["selected_refit_kind"]),places=12)
        self.assertEqual(first.checkpoint["validation"]["strategy"],"stable")
        self.assertEqual(first.checkpoint["validation"]["cv_folds"],2)

    def test_v8_mesh_replay_uses_held_model_and_correct_normalization(self):
        from .train import checkpoint_density
        case = make_case("edge_peak",331,n_field=31,n_local=20)
        builder = lambda b:grid_builder(b,case.local_field)
        grid_builder = lambda b,g:build_cell_integrated_matrix(b,g)
        result,held,masks = fit_with_validation(builder(case.field),case.noisy_spectrum,case.local_field,
            seed=72,adam_steps=2,lbfgs_steps=0,pretrain_steps=0,hidden=8,depth=1,learning_rate=.003,
            smooth_weight=1e-7,tail_weight=.001,spline_weight=0.,spline_points=21,field=case.field,
            forward_builder=builder,grid_forward_builder=grid_builder,selection="stable",cv_folds=2,
            stability_samples=0,restarts=1)
        mesh = result.checkpoint["validation"]["mesh_check"]
        self.assertTrue(mesh["available"])
        self.assertEqual(mesh["points"],39)
        checkpoint = result.checkpoint["heldout_model"]
        fine = np.linspace(case.local_field[0],case.local_field[-1],39)
        replay = checkpoint["amplitude"]*(grid_builder(case.field,fine)@checkpoint_density(checkpoint,fine))+checkpoint["background"]
        expected = np.sqrt(np.mean((replay[~masks[2]]-case.noisy_spectrum[~masks[2]])**2))
        self.assertAlmostEqual(mesh["replay_train_rmse"],expected,places=12)

    @staticmethod
    def objective_sum(terms):
        # The integral prediction is both the data fit and the physical model.
        # Diagnostic aliases must not add the same error twice.
        data = terms["physical_mse"] if "physical_mse" in terms else terms["data_mse"]
        return data + sum(terms.get(name, 0.) for name in
                          ("weighted_spline", "weighted_curvature", "weighted_spectrum_curvature", "weighted_tail", "weighted_center"))

    def assert_direct_residuals(self, checkpoint, density, field, target, training, builder):
        cfg, terms = checkpoint["config"], checkpoint["loss_terms"]
        physical = checkpoint["amplitude"] * (builder(field) @ density) + checkpoint["background"]
        expected = float(np.mean((physical[training] - target[training])**2))
        self.assertAlmostEqual(terms["physical_mse"], expected, places=12)
        self.assertAlmostEqual(terms["data_mse"], expected, places=12)
        self.assertEqual(checkpoint["physics"]["mode"], "hard_integral")
        self.assertEqual(checkpoint["physics"]["gap_rmse"], 0.)
        self.assertEqual(terms.get("weighted_physics", 0.), 0.)
        self.assertNotIn("signal_state_dict", checkpoint)
        self.assertNotIn("auxiliary_spectrum", checkpoint)
        spline = checkpoint["spline"]
        spline_prediction = checkpoint["amplitude"] * (builder(spline["field"]) @ density) + checkpoint["background"]
        expected_weights = trapezoid_weights(spline["field"])
        expected_weights /= expected_weights.sum()
        np.testing.assert_allclose(spline["weights"], expected_weights, rtol=1e-13, atol=1e-13)
        spline_residual = float(expected_weights @ (spline_prediction - spline["intensity"])**2)
        self.assertAlmostEqual(terms["spline_mse"], spline_residual, places=12)
        self.assertAlmostEqual(terms["weighted_spline"], cfg["spline_weight"] * spline_residual, places=12)
        return physical, spline_residual

    def test_single_network_direct_integral_spline_and_exact_objective(self):
        case = make_case("gaussian", 319, n_field=31)
        training, _, _ = split_spectrum(len(case.field), 32, case.field)
        target = case.noisy_spectrum.copy()
        target[np.flatnonzero(training)[0]] = -.03  # Raw data are not clipped to the spline prior.
        cfg = TrainingConfig(hidden=16, depth=2, spline_weight=.1, spline_points=31,
                             spline_smoothing=0., smooth_weight=1e-8, tail_weight=1e-4,
                             adam_steps=17, lbfgs_steps=0, pretrain_steps=0)
        builder = lambda field: build_forward_matrix(field, case.local_field)
        fit = train_pinn(case.forward_matrix, target, case.local_field, seed=51, config=cfg,
                         train_mask=training, field=case.field, forward_builder=builder)
        checkpoint = fit.checkpoint
        physical, spline_residual = self.assert_direct_residuals(
            checkpoint, fit.distribution, case.field, target, training, builder)
        np.testing.assert_allclose(fit.spectrum, physical, rtol=1e-13, atol=1e-13)
        self.assertGreater(spline_residual, 1e-12)
        self.assertTrue(np.isfinite(fit.distribution).all())
        self.assertTrue(np.isfinite(fit.spectrum).all())
        self.assertGreaterEqual(float(fit.spectrum.min()), 0.)
        self.assertAlmostEqual(float(fit.distribution @ trapezoid_weights(case.local_field)), 1., places=12)
        self.assertEqual(checkpoint["parameter_count"], sum(value.numel() for value in checkpoint["state_dict"].values()))
        self.assertEqual(checkpoint.get("signal_parameter_count", 0), 0)
        terms = checkpoint["loss_terms"]
        q = fit.dense_distribution * np.ptp(case.local_field)
        curvature = float(np.mean((np.diff(q, n=2) * (cfg.dense_points - 1)**2)**2))
        self.assertAlmostEqual(terms["weighted_curvature"], cfg.smooth_weight * fit.amplitude**2 * curvature, places=12)
        # Independently solve the complete sum of original-data MSE, spline
        # quadrature and amplitude curvature; normalized concatenated weights
        # must not accidentally increase the curvature coefficient.
        spline = checkpoint["spline"]
        signal = np.r_[case.forward_matrix[training] @ fit.distribution,
                       builder(spline["field"]) @ fit.distribution]
        weights = np.r_[np.full(training.sum(), 1 / training.sum()), cfg.spline_weight * spline["weights"]]
        design = np.column_stack([signal, np.ones(len(signal))]) * np.sqrt(weights[:, None])
        augmented = np.vstack([design, [np.sqrt(cfg.smooth_weight * curvature), 0.]])
        target_augmented = np.r_[np.r_[target[training], spline["intensity"]] * np.sqrt(weights), 0.]
        expected_affine = lsq_linear(augmented, target_augmented, bounds=(0., np.inf), tol=1e-13).x
        np.testing.assert_allclose([fit.amplitude, fit.background], expected_affine, rtol=1e-9, atol=1e-10)
        self.assertAlmostEqual(terms["weighted_tail"], cfg.tail_weight * checkpoint["density_metrics"]["moment2"], places=12)
        self.assertAlmostEqual(fit.final_loss, self.objective_sum(terms), places=12)
        prior = prepare_spline_spectrum(case.field, target, training, n_points=31)
        np.testing.assert_allclose(checkpoint["spline"]["intensity"], prior.intensity, rtol=0., atol=0.)
        self.assertEqual(checkpoint["spline"]["source_points"], int(training.sum()))
        self.assertGreater(checkpoint["spline"]["clipped_points"], 0)
        for row in fit.history:
            self.assertAlmostEqual(row["loss"], self.objective_sum(row), places=12)
            self.assertEqual(row.get("weighted_physics", 0.), 0.)
        self.assertLessEqual(fit.final_loss, fit.history[0]["loss"])

    def test_spline_weight_zero_is_diagnostic_and_positive_weight_enters_projection(self):
        case = make_case("gaussian", 319, n_field=31)
        cfg = TrainingConfig(hidden=16, depth=2, spline_weight=0., spline_points=31,
                             smooth_weight=0., tail_weight=0., adam_steps=0, lbfgs_steps=0, pretrain_steps=0)
        builder = lambda field: build_forward_matrix(field, case.local_field)
        first = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field,
                           seed=4, config=cfg, field=case.field, forward_builder=builder)
        state = first.checkpoint["state_dict"]
        second = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field, seed=4,
                            config=replace(cfg, spline_weight=1.), initial_state=state,
                            field=case.field, forward_builder=builder)
        np.testing.assert_array_equal(first.distribution, second.distribution)
        mask = np.ones(len(case.field), dtype=bool)
        _, first_gap = self.assert_direct_residuals(first.checkpoint, first.distribution,
                                                  case.field, case.noisy_spectrum, mask, builder)
        _, second_gap = self.assert_direct_residuals(second.checkpoint, second.distribution,
                                                   case.field, case.noisy_spectrum, mask, builder)
        self.assertGreater(first_gap, 1e-12)
        self.assertEqual(first.checkpoint["loss_terms"]["weighted_spline"], 0.)
        self.assertAlmostEqual(second.checkpoint["loss_terms"]["weighted_spline"], second_gap, places=12)
        self.assertAlmostEqual(first.final_loss, first.checkpoint["loss_terms"]["physical_mse"], places=12)
        self.assertAlmostEqual(second.final_loss, self.objective_sum(second.checkpoint["loss_terms"]), places=12)

    def test_single_network_fit_and_spline_ignore_excluded_observations(self):
        case = make_case("gaussian", 319, n_field=31)
        training, _, _ = split_spectrum(len(case.field), 32, case.field)
        cfg = TrainingConfig(hidden=16, depth=2, spline_weight=.1, spline_points=31,
                             smooth_weight=1e-8, tail_weight=1e-4, adam_steps=7, lbfgs_steps=0, pretrain_steps=0)
        kwargs = dict(config=cfg, seed=51, train_mask=training, field=case.field,
                      forward_builder=lambda field: build_forward_matrix(field, case.local_field))
        first = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field, **kwargs)
        modified = case.noisy_spectrum.copy()
        modified[~training] += 1000.
        second = train_pinn(case.forward_matrix, modified, case.local_field, **kwargs)
        np.testing.assert_array_equal(first.distribution, second.distribution)
        np.testing.assert_array_equal(first.spectrum, second.spectrum)
        np.testing.assert_array_equal(first.checkpoint["spline"]["intensity"], second.checkpoint["spline"]["intensity"])
        self.assertEqual(first.checkpoint["loss_terms"], second.checkpoint["loss_terms"])
        for name, value in first.checkpoint["state_dict"].items():
            torch.testing.assert_close(value, second.checkpoint["state_dict"][name], rtol=0., atol=0.)

    def test_direct_spline_requires_field_and_a_matching_nonnegative_operator(self):
        case = make_case("gaussian", 319, n_field=31)
        cfg = TrainingConfig(hidden=16, depth=2, spline_weight=.1, spline_points=31,
                             adam_steps=0, lbfgs_steps=0, pretrain_steps=0)
        for field in (None, case.field[:-1], case.field[::-1], np.full(len(case.field), np.nan)):
            with self.subTest(field=None if field is None else np.shape(field)), self.assertRaises(ValueError):
                train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field, config=cfg, field=field)
        with self.assertRaisesRegex(ValueError, "reproduce"):
            train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field, config=cfg,
                       field=case.field, forward_builder=lambda field: 2 * build_forward_matrix(field, case.local_field))
        with self.assertRaises(ValueError):
            train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field, config=cfg,
                       field=case.field, forward_builder=lambda field: -build_forward_matrix(field, case.local_field))

    def test_direct_spline_full_and_held_checkpoints_preserve_original_units(self):
        case = make_case("gaussian", 23, n_field=31)
        target = 7 * case.noisy_spectrum
        builder = lambda field: build_forward_matrix(field, case.local_field)
        full, held, (_, _, test) = fit_with_validation(
            case.forward_matrix, target, case.local_field, seed=15, adam_steps=7, lbfgs_steps=3,
            hidden=16, depth=2, learning_rate=.003, smooth_weight=1e-8, tail_weight=1e-4,
            spline_weight=.1, spline_smoothing=0., spline_points=31, restarts=1,
            field=case.field, forward_builder=builder)
        scale = full.checkpoint["validation"]["training_scale"]
        self.assertGreater(scale, 1.)
        self.assertEqual(len(full.checkpoint["validation"]["candidates"]), 1)
        self.assertAlmostEqual(self.objective_sum(full.checkpoint["loss_terms"]), full.final_loss, places=12)
        held_checkpoint = full.checkpoint["heldout_model"]
        self.assertEqual(held_checkpoint["config"], full.checkpoint["config"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "direct.pt"
            for checkpoint, mask, expected in ((full.checkpoint, np.ones(len(test), dtype=bool), full.spectrum),
                                                (held_checkpoint, ~test, held)):
                with self.subTest(model="full" if mask.all() else "held"):
                    torch.save(checkpoint, path)
                    _, density, amplitude, background = load_density(path)
                    prediction, _ = self.assert_direct_residuals(checkpoint, density, case.field,
                                                                target, mask, builder)
                    np.testing.assert_allclose(prediction, expected, rtol=1e-13, atol=1e-13)
                    np.testing.assert_allclose(amplitude * (case.forward_matrix @ density) + background, expected,
                                               rtol=1e-13, atol=1e-13)
                    cfg = checkpoint["config"]
                    self.assertEqual(cfg["spline_weight"], .1)
                    self.assertNotIn("physics_weight", cfg)
                    self.assertEqual(cfg["smooth_weight"], 1e-8)
                    self.assertAlmostEqual(cfg["tail_weight"], 1e-4 * scale**2, places=12)
                    prior = prepare_spline_spectrum(case.field, target, mask, n_points=31, smoothing=0.)
                    np.testing.assert_allclose(checkpoint["spline"]["intensity"], prior.intensity, rtol=1e-13, atol=1e-13)
                    self.assertEqual(checkpoint["spline"]["source_points"], int(mask.sum()))
                    self.assertAlmostEqual(checkpoint["loss_terms"]["weighted_tail"],
                                           cfg["tail_weight"] * checkpoint["density_metrics"]["moment2"], places=12)
                    for row in checkpoint["history"]:
                        self.assertAlmostEqual(row["loss"], self.objective_sum(row), places=12)
                        self.assertAlmostEqual(row["weighted_spline"], cfg["spline_weight"] * row["spline_mse"], places=12)
                        self.assertAlmostEqual(row["weighted_tail"], cfg["tail_weight"] * row["moment2"], places=12)

    def test_automatic_direct_spline_search_and_report_match_actual_candidates(self):
        from .run_benchmark import loss_table, selection_row
        case = make_case("gaussian", 23, n_field=31)
        fit, _, _ = fit_with_validation(
            case.forward_matrix, case.noisy_spectrum, case.local_field, seed=15,
            adam_steps=0, lbfgs_steps=0, hidden=16, depth=2, learning_rate=.003,
            smooth_weight=1e-8, tail_weight=1e-4, spline_points=31, restarts=1, field=case.field)
        validation = fit.checkpoint["validation"]
        self.assertEqual(validation["spline_candidates"], SPLINE_WEIGHT_CANDIDATES)
        actual_weights = {row["spline_weight"] for row in validation["candidates"]}
        self.assertEqual(actual_weights, set(SPLINE_WEIGHT_CANDIDATES))
        self.assertEqual(len(validation["architecture_candidates"]), 1)
        grid = validation["search_grids"][0]
        self.assertEqual(grid["spline_candidates"], SPLINE_WEIGHT_CANDIDATES)
        self.assertTrue(validation["spline_smoothing_candidates"])
        self.assertTrue(all(row["val_points"] > 0 for row in validation["spline_smoothing_candidates"]))
        table = "\n".join(loss_table([{"name": "gaussian", **selection_row(fit)}]))
        for label in ("λ_spline", "λ₂·A²·curvature"):
            self.assertIn(label, table)

    def test_restart_selection_is_reproducible_and_uses_validation_only(self):
        case = make_case("gaussian", 47, n_field=31)
        kwargs = dict(seed=19, split_seed=37, init_seed=911, restarts=3,
                      adam_steps=3, lbfgs_steps=0, hidden=16, depth=2, learning_rate=.003,
                      smooth_weight=1e-8, tail_weight=1e-4, spline_weight=.1,
                      spline_smoothing=0., spline_points=31, field=case.field)
        first, held, masks = fit_with_validation(case.forward_matrix, case.noisy_spectrum,
                                                case.local_field, **kwargs)
        metadata = first.checkpoint["validation"]
        candidates = metadata["restart_candidates"]
        self.assertEqual(metadata["restarts"], 3)
        self.assertEqual(metadata["split_seed"], 37)
        self.assertEqual(metadata["init_seed"], 911)
        self.assertEqual(len(candidates), 3)
        self.assertEqual(len({row["seed"] for row in candidates}), 3)
        self.assertEqual(candidates[0]["seed"], 911)
        selection = metadata["selection_candidates"]
        self.assertEqual(len(selection), len(candidates) + 1)
        warm = [row for row in selection if row["kind"] == "warm_finalist"]
        self.assertEqual(len(warm), 1)
        fresh = [row for row in selection if row["kind"] != "warm_finalist"]
        self.assertEqual([row["seed"] for row in fresh], [row["seed"] for row in candidates])
        for selected_row, restart_row in zip(fresh, candidates):
            self.assertEqual(selected_row["val_mse"], restart_row["val_mse"])
        chosen = min(selection, key=lambda row: (row["val_mse"], row["seed"], row["kind"]))
        self.assertEqual(metadata["selected_restart_seed"], chosen["seed"])
        self.assertEqual(metadata["selected_candidate_kind"], chosen["kind"])
        modified = case.noisy_spectrum.copy()
        modified[masks[2]] += 1000.
        second, second_held, second_masks = fit_with_validation(
            case.forward_matrix, modified, case.local_field, **kwargs)
        self.assertEqual(metadata["restart_candidates"], second.checkpoint["validation"]["restart_candidates"])
        self.assertEqual(metadata["selection_candidates"], second.checkpoint["validation"]["selection_candidates"])
        self.assertEqual(metadata["selected_restart_seed"], second.checkpoint["validation"]["selected_restart_seed"])
        self.assertEqual(metadata["selected_candidate_kind"], second.checkpoint["validation"]["selected_candidate_kind"])
        self.assertEqual(metadata["held_refit_selection"], second.checkpoint["validation"]["held_refit_selection"])
        np.testing.assert_array_equal(held, second_held)
        for expected, actual in zip(masks, second_masks):
            np.testing.assert_array_equal(expected, actual)
        # Full-data diagnostic refits may use test rows; held-out fit and restart
        # selection must not, and are the quantities checked above.

    def test_initialization_seed_does_not_change_the_data_split(self):
        case = make_case("gaussian", 47, n_field=31)
        kwargs = dict(seed=19, split_seed=37, restarts=1, adam_steps=0, lbfgs_steps=0,
                      hidden=16, depth=2, learning_rate=.003, smooth_weight=1e-8,
                      tail_weight=1e-4, spline_weight=0., spline_smoothing=0., field=case.field)
        first, _, first_masks = fit_with_validation(case.forward_matrix, case.noisy_spectrum,
                                                    case.local_field, init_seed=911, **kwargs)
        second, _, second_masks = fit_with_validation(case.forward_matrix, case.noisy_spectrum,
                                                      case.local_field, init_seed=912, **kwargs)
        expected_masks = split_spectrum(len(case.field), 37, case.field)
        for expected, original, changed in zip(expected_masks, first_masks, second_masks):
            np.testing.assert_array_equal(original, expected)
            np.testing.assert_array_equal(changed, expected)
        self.assertEqual(first.checkpoint["validation"]["selected_restart_seed"], 911)
        self.assertEqual(second.checkpoint["validation"]["selected_restart_seed"], 912)
        self.assertFalse(np.array_equal(first.distribution, second.distribution))

    def test_refit_compares_warm_and_fresh_on_current_training_objective(self):
        case = make_case("gaussian", 47, n_field=31)
        fit, held, (_, _, test) = fit_with_validation(
            case.forward_matrix, 7 * case.noisy_spectrum, case.local_field,
            seed=19, split_seed=37, init_seed=911, restarts=1,
            adam_steps=2, lbfgs_steps=0, pretrain_steps=5, hidden=16, depth=2,
            learning_rate=.003, smooth_weight=1e-8, tail_weight=1e-4,
            spline_weight=.1, spline_smoothing=0., spline_points=31, field=case.field)
        metadata = fit.checkpoint["validation"]
        self.assertEqual(metadata["held_refit_selection"], fit.checkpoint["heldout_model"]["refit_selection"])
        self.assertEqual(metadata["held_refit_kind"], fit.checkpoint["heldout_model"]["selected_refit_kind"])
        for checkpoint, mask, prediction in ((fit.checkpoint, np.ones(len(test), dtype=bool), fit.spectrum),
                                               (fit.checkpoint["heldout_model"], ~test, held)):
            with self.subTest(model="full" if mask.all() else "held"):
                rows = checkpoint["refit_selection"]
                self.assertEqual(len(rows), 2)
                self.assertEqual(len({row["kind"] for row in rows}), 2)
                selected = [row for row in rows if row["kind"] == checkpoint["selected_refit_kind"]]
                self.assertEqual(len(selected), 1)
                loss = self.objective_sum(checkpoint["loss_terms"])
                self.assertAlmostEqual(selected[0]["loss"], loss, places=11)
                self.assertLessEqual(loss, min(row["loss"] for row in rows) + 1e-12)
                expected_mse = float(np.mean((prediction[mask] - 7 * case.noisy_spectrum[mask])**2))
                self.assertAlmostEqual(selected[0]["data_mse"], expected_mse, places=11)
                self.assertNotIn("signal_state_dict", checkpoint)
                self.assertNotIn("auxiliary_spectrum", checkpoint)

    def test_log_coordinate_is_one_input_and_preserves_physical_penalty_grid(self):
        case = make_case("gaussian", 47, n_field=31)
        cfg = TrainingConfig(hidden=16, depth=2, coordinate="log", coordinate_scale=.05,
                             dense_points=101, pretrain_steps=0, adam_steps=3, lbfgs_steps=0,
                             smooth_weight=1e-8, tail_weight=1e-4)
        fit = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field,
                         seed=911, config=cfg)
        model = DistributionNet(cfg.hidden, cfg.depth, cfg.activation).double()
        model.load_state_dict(fit.checkpoint["state_dict"])
        self.assertEqual(model.network[0].in_features, 1)
        self.assertEqual(sum(value.numel() for value in model.parameters()), fit.checkpoint["parameter_count"])
        self.assertEqual(list(model.named_buffers()), [])
        span = float(np.ptp(case.local_field))
        x = (case.local_field - case.local_field[0]) / span
        xd = np.linspace(0., 1., cfg.dense_points)
        u = np.log1p(x / cfg.coordinate_scale) / np.log1p(1 / cfg.coordinate_scale)
        ud = np.log1p(xd / cfg.coordinate_scale) / np.log1p(1 / cfg.coordinate_scale)
        np.testing.assert_array_equal(u[[0, -1]], [0., 1.])
        np.testing.assert_array_equal(ud[[0, -1]], [0., 1.])
        with torch.no_grad():
            raw = model(torch.tensor((2 * u - 1)[:, None])) * torch.tensor(x * (1 - x)**2)
            normalizer = raw @ torch.tensor(trapezoid_weights(case.local_field))
            density = raw / normalizer
            dense_density = (model(torch.tensor((2 * ud - 1)[:, None]))
                             * torch.tensor(xd * (1 - xd)**2) / normalizer)
            expected_curvature = float(derivative_penalties(dense_density * span, 1 / (cfg.dense_points - 1))[1])
        np.testing.assert_allclose(fit.distribution, density.numpy(), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(fit.dense_distribution, dense_density.numpy(), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(fit.dense_grid, case.local_field[0] + span * xd, rtol=0., atol=1e-16)
        np.testing.assert_array_equal(fit.distribution[[0, -1]], [0., 0.])
        self.assertAlmostEqual(fit.roughness, expected_curvature, places=9)
        self.assertAlmostEqual(fit.checkpoint["loss_terms"]["weighted_curvature"],
                               cfg.smooth_weight * fit.amplitude**2 * expected_curvature, places=12)
        physical_moment = float((trapezoid_weights(case.local_field) * x**2) @ fit.distribution)
        self.assertAlmostEqual(fit.checkpoint["density_metrics"]["moment2"], physical_moment, places=12)
        self.assertAlmostEqual(fit.checkpoint["loss_terms"]["weighted_tail"],
                               cfg.tail_weight * physical_moment, places=12)
        np.testing.assert_allclose(fit.spectrum, fit.amplitude * (case.forward_matrix @ fit.distribution) + fit.background,
                                   rtol=1e-13, atol=1e-13)

    def test_log_coordinate_checkpoint_roundtrip_and_old_linear_versions(self):
        case = make_case("gaussian", 47, n_field=31)
        cfg = TrainingConfig(hidden=16, depth=2, coordinate="log", coordinate_scale=.05,
                             dense_points=101, pretrain_steps=0, adam_steps=2, lbfgs_steps=0)
        fit = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field,
                         seed=911, config=cfg)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "coordinate.pt"
            fit.save(path)
            for grid, expected in ((case.local_field, fit.distribution),
                                   (fit.dense_grid, fit.dense_distribution)):
                loaded_grid, loaded_density, amplitude, background = load_density(path, grid)
                np.testing.assert_array_equal(loaded_grid, grid)
                np.testing.assert_allclose(loaded_density, expected, rtol=1e-13, atol=1e-13)
                self.assertEqual(amplitude, fit.amplitude)
                self.assertEqual(background, fit.background)
            linear = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field,
                                seed=911, config=replace(cfg, coordinate="linear"))
            for version in ("5.0", "5.1", "6.0", "7.0"):
                with self.subTest(version=version):
                    old = dict(linear.checkpoint, version=version)
                    old["config"] = {key: value for key, value in linear.checkpoint["config"].items()
                                     if key not in ("coordinate", "coordinate_scale")}
                    if version == "6.0":
                        old["config"].update(physics_weight=100., physics_points=281,
                                              signal_hidden=64, signal_depth=3)
                    torch.save(old, path)
                    _, restored, _, _ = load_density(path)
                    np.testing.assert_allclose(restored, linear.distribution, rtol=1e-13, atol=1e-13)

    def test_invalid_coordinate_and_scale_are_rejected_before_network_creation(self):
        case = make_case("gaussian", 47, n_field=31)
        cfg = TrainingConfig(hidden=16, depth=2, pretrain_steps=0, adam_steps=0, lbfgs_steps=0)
        invalid = [replace(cfg, coordinate=value) for value in ("auto", "fourier", "", None)]
        invalid += [replace(cfg, coordinate_scale=value) for value in (0., -.1, np.nan, np.inf)]
        for config in invalid:
            with self.subTest(coordinate=config.coordinate, scale=config.coordinate_scale):
                with patch("pinn.train.make_model") as factory, self.assertRaises(ValueError):
                    train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field, config=config)
                factory.assert_not_called()

    def test_auto_coordinate_search_checks_both_plain_input_maps(self):
        case = make_case("gaussian", 47, n_field=31)
        fit, _, _ = fit_with_validation(
            case.forward_matrix, case.noisy_spectrum, case.local_field,
            seed=19, restarts=1, adam_steps=0, lbfgs_steps=0, pretrain_steps=0,
            hidden=16, depth=2, learning_rate=.003, smooth_weight=1e-8,
            tail_weight=1e-4, spline_weight=0., coordinate="auto", coordinate_scale=.05)
        metadata = fit.checkpoint["validation"]
        self.assertEqual(len(metadata["architecture_candidates"]), 2)
        self.assertEqual({row["coordinate"] for row in metadata["architecture_candidates"]}, {"linear", "log"})
        self.assertEqual({row["coordinate"] for row in metadata["search_grids"]}, {"linear", "log"})
        self.assertIn(metadata["chosen"]["coordinate"], ("linear", "log"))
        self.assertEqual(fit.config.coordinate, metadata["chosen"]["coordinate"])
        for row in metadata["candidates"]:
            self.assertGreaterEqual(row["observable_curvature"], 0.)
            self.assertTrue(np.isfinite(row["observable_curvature"]))
            self.assertAlmostEqual(row["observable_curvature"], row["amplitude"]**2 * row["dense_roughness"], places=10)
        shortlist = metadata["shortlist_indices"]
        best = min((metadata["candidates"][index] for index in shortlist),
                   key=lambda row: row["validation_mse"])
        threshold = best["validation_mse"] + min(best["validation_se"], .05 * best["validation_mse"])
        expected_eligible = [index for index in shortlist
                             if metadata["candidates"][index]["validation_mse"] <= threshold]
        self.assertEqual(metadata["eligible_indices"], expected_eligible)
        self.assertLessEqual(metadata["chosen"]["validation_mse"], threshold)
        self.assertEqual(metadata["chosen"]["observable_curvature"],
                         min(metadata["candidates"][index]["observable_curvature"] for index in expected_eligible))

    def test_plot_distinguishes_full_refit_from_actual_held_prediction(self):
        from argparse import ArgumentParser
        import matplotlib.pyplot as plt
        from .run_benchmark import add_training_arguments, compare_spectrum
        case = make_case("gaussian", 47, n_field=31)
        parser = ArgumentParser()
        add_training_arguments(parser)
        args = parser.parse_args(["--adam-steps", "0", "--lbfgs-steps", "0", "--pretrain-steps", "0",
                                  "--hidden", "16", "--depth", "2", "--learning-rate", ".003",
                                  "--smooth-weight", "1e-8", "--tail-weight", "1e-4", "--spline-weight", "0",
                                  "--spline-smoothing", "0", "--spline-points", "31", "--restarts", "1",
                                  "--coordinate", "log"])
        captured = []
        with tempfile.TemporaryDirectory() as folder, patch("pinn.run_benchmark.save_figure") as saver:
            saver.side_effect = lambda figure, path: captured.append(figure)
            _, _, fit, _ = compare_spectrum(case.field, case.noisy_spectrum, case.local_field,
                                             Path(folder), "gaussian", args.seed, args)
        self.assertEqual(len(captured), 2)  # reconstruction + intentional v9.12 diagnostic figure
        plt.close(captured[1])
        figure = captured[0]
        try:
            measured_lines = {line.get_label(): line for line in figure.axes[1].lines}
            self.assertIn("PINN: full refit", measured_lines)
            self.assertIn("PINN: train+validation refit", measured_lines)
            self.assertIn("Tikhonov: train+validation refit", measured_lines)
            self.assertIn("Original TEST points", measured_lines)
            test = fit.checkpoint["validation"]["test"]
            np.testing.assert_array_equal(measured_lines["Original TEST points"].get_xdata(), case.field[test])
            np.testing.assert_array_equal(measured_lines["Original TEST points"].get_ydata(), case.noisy_spectrum[test])
            held = fit.checkpoint["heldout_model"]["physics"]
            np.testing.assert_array_equal(measured_lines["PINN: train+validation refit"].get_xdata(), held["field"])
            np.testing.assert_array_equal(measured_lines["PINN: train+validation refit"].get_ydata(), held["prediction"])
            residual_lines = {line.get_label(): line for line in figure.axes[3].lines}
            self.assertIn("PINN held(TEST) errors", residual_lines)
            predicted_test = np.interp(case.field[test], held["field"], held["prediction"])
            np.testing.assert_array_equal(residual_lines["PINN held(TEST) errors"].get_xdata(), case.field[test])
            np.testing.assert_allclose(residual_lines["PINN held(TEST) errors"].get_ydata(),
                                       predicted_test - case.noisy_spectrum[test], rtol=1e-13, atol=1e-13)
        finally:
            plt.close(figure)

    def test_invalid_restart_configuration_is_rejected_before_training(self):
        case = make_case("gaussian", 47, n_field=31)
        for value in (0, -1, 1.5, True):
            with self.subTest(restarts=value), patch("pinn.train.train_pinn") as fitter:
                with self.assertRaises(ValueError):
                    fit_with_validation(case.forward_matrix, case.noisy_spectrum, case.local_field,
                                        seed=19, restarts=value, adam_steps=0, lbfgs_steps=0)
                fitter.assert_not_called()

    def test_spline_uses_only_training_values_and_preserves_raw_measurements(self):
        field = np.linspace(.5, .95, 15)
        intensity = np.array([-.2, .01, .04, -.03, .2, .5, .4, .9, .3, .1, -.04, .05, .03, .02, -.1])
        training = np.zeros(15, dtype=bool)
        training[[2, 3, 5, 7, 10, 12]] = True
        original_field, original_intensity, original_mask = field.copy(), intensity.copy(), training.copy()
        first = prepare_spline_spectrum(field, intensity, training, n_points=41, smoothing=0.)
        modified = intensity.copy()
        modified[~training] += np.arange((~training).sum()) + 1000.
        second = prepare_spline_spectrum(field, modified, training, n_points=41, smoothing=0.)
        for name in ("field", "intensity", "weights"):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        np.testing.assert_array_equal(field, original_field)
        np.testing.assert_array_equal(intensity, original_intensity)
        np.testing.assert_array_equal(training, original_mask)
        self.assertLess(float(intensity[training].min()), 0.)
        self.assertGreaterEqual(float(first.intensity.min()), 0.)
        self.assertEqual(first.clipped_points, 2)
        self.assertEqual(first.source_points, int(training.sum()))
        self.assertEqual(first.source_min, field[training][0])
        self.assertEqual(first.source_max, field[training][-1])
        np.testing.assert_allclose(first.interpolator(field[training]), np.maximum(intensity[training], 0.), atol=1e-14)
        self.assertTrue(np.isnan(first.interpolator([field[0], field[-1]])).all())
        self.assertEqual(first.field[0], first.source_min)
        self.assertEqual(first.field[-1], first.source_max)

    def test_zero_smoothing_pchip_does_not_overshoot_neighbouring_knots(self):
        field = np.array([.5, .53, .6, .72, .78, .95])
        intensity = np.array([0., .4, 1., .1, .3, 0.])
        spline = prepare_spline_spectrum(field, intensity, np.ones(6, dtype=bool), n_points=281)
        for index in range(len(field) - 1):
            points = np.linspace(field[index], field[index + 1], 101)
            values = spline.interpolator(points)
            lower, upper = sorted(intensity[index:index + 2])
            self.assertGreaterEqual(float(values.min()), lower - 1e-14)
            self.assertLessEqual(float(values.max()), upper + 1e-14)
            differences = np.diff(values)
            direction = np.sign(intensity[index + 1] - intensity[index])
            self.assertTrue(np.all(direction * differences >= -1e-14))

    def test_adaptive_spline_protects_a_narrow_peak_and_preserves_between_knot_shape(self):
        field = np.linspace(.5, .95, 81)
        intensity = np.full(len(field), .02)
        intensity[40] = 1.
        spline = prepare_spline_spectrum(field, intensity, np.ones(len(field), dtype=bool),
                                         n_points=281, smoothing=30.)
        self.assertEqual(spline.smoothing_method, "adaptive_nonnegative_knots_pchip_v7")
        self.assertEqual(spline.noise_estimator, "MAD_nonuniform_linear_residuals")
        self.assertGreater(spline.protected_points, 0)
        self.assertEqual(len(spline.curvature_weights), len(field) - 2)
        self.assertGreaterEqual(float(spline.curvature_weights.min()), 1e-4)
        self.assertLess(float(spline.curvature_weights.min()), .01)
        self.assertLessEqual(float(spline.curvature_weights.max()), 1.)
        self.assertEqual(int(np.argmax(spline.smoothed_knots)), 40)
        self.assertGreater(spline.smoothed_knots[40], .95)
        self.assertGreaterEqual(float(spline.intensity.min()), 0.)
        for index in range(len(field) - 1):
            values = spline.interpolator(np.linspace(field[index], field[index + 1], 17))
            lower, upper = sorted(spline.smoothed_knots[index:index + 2])
            self.assertGreaterEqual(float(values.min()), lower - 1e-14)
            self.assertLessEqual(float(values.max()), upper + 1e-14)

    def test_adaptive_spline_is_train_only_unit_invariant_and_preserves_original_values(self):
        rng = np.random.default_rng(123)
        field = np.linspace(.5, .95, 41)
        intensity = .1 + np.exp(-.5 * ((field - .724) / .037)**2) + rng.normal(0., .01, len(field))
        training = np.arange(len(field)) % 3 != 1
        original_field, original_intensity = field.copy(), intensity.copy()
        first = prepare_spline_spectrum(field, intensity, training, n_points=31, smoothing=3.)
        modified = intensity.copy()
        modified[~training] += 1000.
        excluded = prepare_spline_spectrum(field, modified, training, n_points=281, smoothing=3.)
        np.testing.assert_array_equal(first.smoothed_knots, excluded.smoothed_knots)
        np.testing.assert_array_equal(first.curvature_weights, excluded.curvature_weights)
        self.assertEqual(first.noise_std, excluded.noise_std)
        self.assertEqual(first.protected_points, excluded.protected_points)
        np.testing.assert_array_equal(first.source_field, field[training])
        np.testing.assert_array_equal(first.source_intensity, intensity[training])
        np.testing.assert_array_equal(field, original_field)
        np.testing.assert_array_equal(intensity, original_intensity)
        rescaled = prepare_spline_spectrum(1000. * field + 20., 7. * intensity, training,
                                           n_points=31, smoothing=3.)
        np.testing.assert_allclose(rescaled.smoothed_knots / 7., first.smoothed_knots, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rescaled.curvature_weights, first.curvature_weights, rtol=1e-11, atol=1e-12)
        self.assertAlmostEqual(rescaled.noise_std / 7., first.noise_std, places=12)
        self.assertEqual(rescaled.protected_points, first.protected_points)
        self.assertEqual(SPLINE_SMOOTHING_CANDIDATES, (0., .3, 1., 3., 10., 30.))

    def test_adaptive_spline_reduces_noise_on_a_smooth_fixed_seed_fixture(self):
        field = np.linspace(.5, .95, 81)
        truth = .5 + .15 * np.sin(2 * np.pi * (field - .5) / .45)
        noisy = truth + np.random.default_rng(123).normal(0., .02, len(field))
        spline = prepare_spline_spectrum(field, noisy, np.ones(len(field), dtype=bool),
                                         n_points=281, smoothing=3.)
        denoised = spline.interpolator(field)
        self.assertLess(float(np.mean((denoised - truth)**2)), float(np.mean((noisy - truth)**2)))
        self.assertGreater(spline.noise_std, 0.)
        # Smoothing improves this known smooth fixture; this assertion does not
        # claim that every experimental spectrum or narrow feature improves.

    def test_spline_weights_are_normalized_quadrature_not_extra_observations(self):
        field = np.array([.5, .51, .55, .64, .75, .95])
        intensity = 2 * field + .1
        for points in (5, 31, 281):
            spline = prepare_spline_spectrum(field, intensity, np.ones(len(field), dtype=bool), n_points=points)
            expected = trapezoid_weights(spline.field)
            expected /= expected.sum()
            np.testing.assert_allclose(spline.weights, expected, rtol=1e-14, atol=1e-14)
            self.assertAlmostEqual(float(spline.weights.sum()), 1., places=14)
            self.assertTrue(np.all(spline.weights > 0.))
            self.assertAlmostEqual(float(spline.weights @ np.ones(points)), 1., places=14)
            self.assertAlmostEqual(float(spline.weights @ spline.intensity),
                                   float((intensity[0] + intensity[-1]) / 2), places=13)

    def test_spline_smoothing_scores_original_validation_inside_hull_only(self):
        field = np.linspace(.5, .95, 15)
        intensity = .5 + .3 * np.sin(np.arange(15))
        training = np.zeros(15, dtype=bool)
        validation = np.zeros(15, dtype=bool)
        training[[3, 5, 7, 9, 11]] = True
        validation[[0, 4, 8, 14]] = True
        inside = validation & (field >= field[training][0]) & (field <= field[training][-1])
        candidates = (0., .3, 3.)
        chosen, rows = select_spline_smoothing(field, intensity, training, validation, candidates, n_points=31)
        self.assertEqual(len(rows), len(candidates))
        for row in rows:
            prior = prepare_spline_spectrum(field, intensity, training, n_points=31, smoothing=row["smoothing"])
            expected = float(np.mean((prior.interpolator(field[inside]) - intensity[inside])**2))
            self.assertAlmostEqual(row["val_mse"], expected, places=14)
            self.assertEqual(row["val_points"], 2)
        best = min(rows, key=lambda row: (row["val_mse"], row["smoothing"]))
        self.assertEqual(chosen.smoothing, best["smoothing"])
        self.assertEqual(chosen.validation_mse, best["val_mse"])
        modified = intensity.copy()
        modified[~(training | inside)] += 1000.  # Test rows and outside-hull validation cannot influence selection.
        unchanged, other_rows = select_spline_smoothing(field, modified, training, validation, candidates, n_points=31)
        self.assertEqual(rows, other_rows)
        np.testing.assert_array_equal(chosen.intensity, unchanged.intensity)

    def test_spline_without_inside_validation_uses_explicit_zero_smoothing(self):
        field = np.linspace(.5, .95, 15)
        intensity = .5 + .3 * np.sin(np.arange(15))
        training = np.zeros(15, dtype=bool)
        validation = np.zeros(15, dtype=bool)
        training[[3, 5, 7, 9, 11]] = True
        validation[[0, 14]] = True
        spline, rows = select_spline_smoothing(field, intensity, training, validation,
                                              candidates=(.3, 3.), n_points=31)
        self.assertEqual(spline.smoothing, 0.)
        self.assertIsNone(spline.validation_mse)
        self.assertEqual(rows, [{"smoothing": 0., "val_mse": None, "val_points": 0}])
        self.assertTrue(np.isnan(spline.interpolator(field[validation])).all())

    def test_spline_rejects_invalid_inputs_and_overlapping_validation(self):
        field = np.linspace(.5, .95, 15)
        intensity = np.ones(15)
        training = np.arange(15) % 2 == 0
        for changes in ({"n_points": 4}, {"n_points": 31.5}, {"n_points": True},
                        {"smoothing": -1.}, {"smoothing": np.nan}, {"smoothing": np.inf}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                prepare_spline_spectrum(field, intensity, training, **changes)
        with self.assertRaises(ValueError):
            prepare_spline_spectrum(field[::-1], intensity, training)
        with self.assertRaises(ValueError):
            prepare_spline_spectrum(field, intensity, training.astype(int))
        with self.assertRaises(ValueError):
            prepare_spline_spectrum(field, intensity, np.zeros(15, dtype=bool))
        with self.assertRaises(ValueError):
            select_spline_smoothing(field, intensity, training, training)
        with self.assertRaises(ValueError):
            select_spline_smoothing(field, intensity, training, ~training, candidates=())

    def test_cell_kernel_against_independent_continuous_integral(self):
        grid = np.array([1e-6, .001, .003, .02, .04, .11, .2])
        field = np.array([.55, .7243, .72525, .731, .84, .95])
        density = np.array([0., .5, 1.1, 2., 1.5, .2, .01])
        prediction = build_cell_integrated_matrix(field, grid) @ density
        expected = []
        for b in field:
            lo = max(grid[0], abs(b - .72525))
            if lo >= grid[-1]:
                expected.append(0.)
                continue
            def integrand(local):
                return (b*b-local*local+.72525**2)/(local*b*b) * np.interp(local, grid, density)
            expected.append(quad(integrand, lo, grid[-1], points=grid[(grid>lo)&(grid<grid[-1])],
                                 epsabs=1e-10, epsrel=1e-10)[0])
        np.testing.assert_allclose(prediction, expected, atol=1e-10, rtol=1e-10)
        self.assertTrue(np.all(build_cell_integrated_matrix(field, grid) >= 0))

    def test_cell_quadrature_converges_for_smooth_density(self):
        field = np.array([.71, .7233, .725, .74, .78])
        predictions = []
        for n in (70, 281, 1121):
            grid = np.linspace(1e-6, .2, n)
            density = grid * np.exp(-.5 * ((grid-.006)/.003)**2)
            density /= density @ trapezoid_weights(grid)
            predictions.append(build_cell_integrated_matrix(field, grid) @ density)
        self.assertLess(np.linalg.norm(predictions[1]-predictions[2]),
                        np.linalg.norm(predictions[0]-predictions[2]) / 5)

    def test_entry_scripts_save_only_images_and_final_report(self):
        """Zero-step smoke runs check output layout, not reconstruction quality."""
        repository = Path(__file__).resolve().parents[1]
        jobs = (
            ("pinn.run_benchmark", ["--cases", "gaussian"], {"gaussian.png", "gaussian_diagnostics.png", "report.md"}),
            ("pinn.benchmark_real", ["--temperatures", "8.5"],
             {"8.50K.png", "8.50K_diagnostics.png", "rmse_by_temperature.png", "report.md"}),
            ("pinn.benchmark_real", ["--temperatures", "20", "--activation", "silu",
                                     "--integration-points", "281", "--quadrature", "cell",
                                     "--no-center-anchor"],
             {"20.00K.png", "20.00K_diagnostics.png", "rmse_by_temperature.png", "report.md"}),
        )
        with tempfile.TemporaryDirectory() as folder:
            for index, (module, filters, expected) in enumerate(jobs):
                output = Path(folder) / str(index)
                result = subprocess.run(
                    [sys.executable, "-m", module, *filters, "--output", str(output),
                     "--adam-steps", "0", "--lbfgs-steps", "0", "--pretrain-steps", "0", "--hidden", "32",
                     "--depth", "2", "--learning-rate", ".003",
                     "--smooth-weight", "1e-8", "--tail-weight", "1e-4",
                     "--spline-weight", ".1", "--spline-smoothing", "0",
                     "--spline-points", "31", "--restarts", "1"],
                    cwd=repository, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual({path.name for path in output.iterdir()}, expected)
                report = (output / "report.md").read_text(encoding="utf-8")
                self.assertIn("Готово 1/1", report)
                self.assertIn(f"Версия: **{MODEL_VERSION}**", report)
                self.assertIn("MLP (2 x 32", report)
                self.assertIn("lambda2*A^2", report)
                self.assertIn("Хвосты локального распределения", report)

    def test_baseline_against_functions_extracted_from_original_script(self):
        """Execute the actual original functions, with no original file writes."""
        original = Path(__file__).resolve().parents[1] / "reconstruct_field_distribution.py"
        source = ast.parse(original.read_text(encoding="utf-8"))
        names = {"K_new", "solve_with_lambda", "compute_gcv"}
        functions = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
        env = {"np": np, "lsq_linear": lsq_linear, "BL": 0.72525, "num_Bloc": 70, "use_nonneg": True}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(original), "exec"), env)
        case = make_case("gaussian", 31)
        kernel = nmr_kernel(case.field, case.local_field)
        scalar_kernel = np.array([[env["K_new"](b, x) for x in case.local_field] for b in case.field])
        np.testing.assert_allclose(kernel, scalar_kernel, rtol=1e-13, atol=1e-12)
        # Form the penalty independently from the formula in the diploma file.
        n = 70
        penalty = np.diag(np.ones(n-1), -1) - 2*np.diag(np.ones(n)) + np.diag(np.ones(n-1), 1)
        np.testing.assert_array_equal(penalty, diploma_penalty(n))
        extended_penalty = np.zeros((n, n+1))
        extended_penalty[:, :n] = penalty
        env.update(K=kernel, K_ext=np.hstack([kernel, np.ones((len(case.field), 1))]),
                   D_ext=extended_penalty, g_vals=case.noisy_spectrum)
        candidates = np.array([1., 1e3, 1e5, 1e7])
        original_scores = []
        for value in candidates:
            original_solution, _ = env["solve_with_lambda"](value)
            distribution, background = _solve_diploma(kernel, case.noisy_spectrum, penalty, value)
            np.testing.assert_allclose(np.r_[distribution, background], original_solution, rtol=1e-11, atol=1e-11)
            original_scores.append(env["compute_gcv"](value))
        result = solve_tikhonov_diploma(kernel, case.noisy_spectrum, lambdas=candidates)
        self.assertEqual(result.lambda_value, candidates[np.argmin(original_scores)])

    def test_mlp_has_no_fourier_or_spline_features(self):
        model = DistributionNet().double()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 8513)
        self.assertEqual(model.network[0].in_features, 1)
        density = model(torch.linspace(-1, 1, 281, dtype=torch.float64)[:, None])
        self.assertEqual(density.shape, (281,))
        self.assertTrue(torch.all(density > 0))
        self.assertEqual(list(model.named_buffers()), [])

    def test_only_plain_mlp_activations_and_configuration_are_available(self):
        from . import model as model_module
        coordinates = torch.linspace(-1, 1, 281, dtype=torch.float64)[:, None]
        for activation in ("tanh", "silu"):
            model = DistributionNet(hidden=32, depth=2, activation=activation).double()
            self.assertEqual(model.network[0].in_features, 1)
            self.assertTrue(torch.all(model(coordinates) > 0))
        self.assertFalse(hasattr(model_module, "GaussianMixtureNet"))
        for removed in ("representation", "fourier_max", "gaussian_components", "edge_weight", "slope_weight",
                        "physics_weight", "physics_points", "signal_hidden", "signal_depth"):
            self.assertNotIn(removed, asdict(TrainingConfig()))
        with self.assertRaises(TypeError):
            DistributionNet(fourier_max=4)
        with self.assertRaises(ValueError):
            DistributionNet(activation="relu")

    def test_positive_full_fit_diagnostic_matches_independent_bvls_on_real_data(self):
        from .data import load_field_sweep
        from .run_benchmark import positive_fit_floor
        data_folder = Path(__file__).resolve().parents[1] / "test_data"
        grid = np.linspace(1e-6, .2, 281)
        for temperature in (7.5, 12.):
            with self.subTest(temperature=temperature):
                measured = load_field_sweep(data_folder / f"FieldSweep {temperature:.2f}K.txt")
                target = measured.intensity / np.max(np.abs(measured.intensity))
                forward = build_cell_integrated_matrix(measured.field, grid)
                design = np.column_stack((forward, np.ones(len(target))))
                self.assertGreater(design.shape[1], design.shape[0])
                # Independently construct and solve the complete positive
                # full-data inverse diagnostic, using a tighter tolerance.
                reference = lsq_linear(design, target, bounds=(0., np.inf),
                                       method="bvls", tol=1e-13, max_iter=2000)
                self.assertTrue(reference.success, reference.message)
                self.assertTrue(np.isfinite(reference.x).all())
                expected = float(np.sqrt(np.mean((design @ reference.x - target)**2)))
                actual = positive_fit_floor(forward, target)
                self.assertAlmostEqual(actual, expected, places=10)
                self.assertGreaterEqual(actual, 0.)

    def test_positive_full_fit_diagnostic_rejects_failed_or_nonfinite_solver(self):
        from .run_benchmark import positive_fit_floor
        forward = np.array([[.2, .4, .1], [.1, .5, .3]])
        target = np.array([.3, .5])
        malformed = ((False, np.ones(4)),
                     (True, np.array([0., np.nan, .1, 0.])),
                     (True, np.array([0., np.inf, .1, 0.])))
        for success, parameters in malformed:
            with self.subTest(success=success, parameters=parameters):
                result = SimpleNamespace(success=success, x=parameters)
                with patch("pinn.run_benchmark.lsq_linear", return_value=result) as solver:
                    with self.assertRaisesRegex(RuntimeError, "did not converge"):
                        positive_fit_floor(forward, target)
                solver.assert_called_once()
                args, kwargs = solver.call_args
                np.testing.assert_array_equal(args[0], np.column_stack((forward, np.ones(len(target)))))
                np.testing.assert_array_equal(args[1], target)
                self.assertEqual(kwargs["method"], "bvls")
                self.assertEqual(kwargs["max_iter"], 1000)
                self.assertEqual(kwargs["tol"], 1e-12)
                self.assertEqual(kwargs["bounds"], (0., np.inf))

    def test_positive_affine_projection_matches_exact_nnls(self):
        rng = np.random.default_rng(14)
        for n in (7, 30):
            for example in range(8):
                signal = rng.uniform(0, 10, n)
                target = rng.normal(example - 2, 1, n)
                for ridge in (0., 1e-8, .001, .5, 100.):
                    with self.subTest(points=n, example=example, ridge=ridge):
                        # An independent augmented LS uses SUM of residuals;
                        # sqrt(n*ridge) is essential to reproduce the MEAN loss.
                        matrix = np.vstack([np.column_stack([signal, np.ones(n)]),
                                            [np.sqrt(n * ridge), 0.]])
                        expected = lsq_linear(matrix, np.r_[target, 0.],
                                              bounds=(0, np.inf), tol=1e-13).x
                        actual = positive_affine_projection(torch.tensor(signal), torch.tensor(target), ridge)
                        np.testing.assert_allclose([float(v) for v in actual], expected, atol=1e-8)
        signal = torch.linspace(1, 4, 30, dtype=torch.float64)
        target = 2 * signal + .4
        ridge = torch.tensor(.2, dtype=torch.float64, requires_grad=True)
        amplitude, background = positive_affine_projection(signal, target, ridge)
        objective = (amplitude * signal + background - target).square().mean() + ridge * amplitude.square()
        objective.backward()
        self.assertAlmostEqual(float(ridge.grad), float(amplitude.detach().square()), places=12)

    def test_weighted_affine_projection_matches_independent_augmented_nnls(self):
        rng = np.random.default_rng(614)
        for n in (7, 31):
            signal = rng.uniform(.1, 10., n)
            weights = rng.uniform(.01, 2., n)
            weights[0] = 0.  # Zero-weight collocation points carry no residual information.
            normalized = weights / weights.sum()
            for offset in (-3., .3, 3.):
                target = 1.2 * signal + offset + rng.normal(0., 1., n)
                for ridge in (0., 1e-8, .01, 100.):
                    with self.subTest(points=n, offset=offset, ridge=ridge):
                        design = np.column_stack([signal, np.ones(n)]) * np.sqrt(normalized[:, None])
                        augmented = np.vstack([design, [np.sqrt(ridge), 0.]])
                        expected = lsq_linear(augmented, np.r_[target * np.sqrt(normalized), 0.],
                                              bounds=(0., np.inf), tol=1e-13).x
                        arguments = (torch.tensor(signal), torch.tensor(target), ridge)
                        actual = positive_affine_projection(*arguments, weights=torch.tensor(weights))
                        rescaled = positive_affine_projection(*arguments, weights=7 * torch.tensor(weights))
                        np.testing.assert_allclose([float(value) for value in actual], expected, atol=1e-8)
                        np.testing.assert_allclose([float(value) for value in rescaled], expected, atol=1e-8)
        changed = target.copy()
        changed[0] += 1e6
        ignored = positive_affine_projection(torch.tensor(signal), torch.tensor(changed), ridge,
                                            weights=torch.tensor(weights))
        np.testing.assert_allclose([float(value) for value in ignored], expected, atol=1e-8)

    def test_weighted_projection_rejects_invalid_weights_and_preserves_nonnegative_output(self):
        signal = torch.tensor([.2, 1., 3., 5.], dtype=torch.float64)
        target = torch.tensor([-5., -.1, .2, -2.], dtype=torch.float64)
        for weights in (torch.zeros(4), torch.tensor([1., -1., 1., 1.]),
                        torch.tensor([1., float("nan"), 1., 1.]), torch.ones(3)):
            with self.subTest(weights=weights.tolist()), self.assertRaises(ValueError):
                positive_affine_projection(signal, target, .01, weights=weights.double())
        amplitude, background = positive_affine_projection(signal, target, .01,
                                                           weights=torch.tensor([.1, .2, .3, .4]))
        self.assertGreaterEqual(float(amplitude), 0.)
        self.assertGreaterEqual(float(background), 0.)
        self.assertTrue(torch.all(amplitude * signal + background >= 0.))
        constant = torch.ones(4, dtype=torch.float64)
        amplitude, background = positive_affine_projection(constant, torch.full_like(constant, 2.5), .1)
        self.assertAlmostEqual(float(amplitude), 0., places=12)
        self.assertAlmostEqual(float(background), 2.5, places=12)

    def test_derivative_scaling_is_independent_of_dense_grid_size(self):
        # q(x)=x^2 has q''=2, so the curvature loss must be 4 on ANY grid.
        for n in (70, 281, 561):
            x = np.linspace(0, 1, n)
            q = torch.tensor(x**2, dtype=torch.float64)
            _, curvature_loss = derivative_penalties(q, x[1] - x[0])
            self.assertAlmostEqual(float(curvature_loss), 4., places=8)

    def test_derivative_penalty_gradients_and_linear_density(self):
        x = torch.linspace(0, 1, 281, dtype=torch.float64)
        slope_loss, curvature_loss = derivative_penalties(3 * x + 2, 1 / 280)
        self.assertAlmostEqual(float(slope_loss), 9., places=10)
        self.assertAlmostEqual(float(curvature_loss), 0., places=10)
        q = (x**2).requires_grad_()
        slope_loss, curvature_loss = derivative_penalties(q, 1 / 280)
        (slope_loss + curvature_loss).backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertGreater(float(q.grad.abs().max()), 0.)

    def test_short_adam_run_keeps_an_improved_state_without_lbfgs(self):
        case = make_case("gaussian", 12)
        initial = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field,
                             config=TrainingConfig(hidden=32, depth=2, adam_steps=0, lbfgs_steps=0))
        trained = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field,
                             config=TrainingConfig(hidden=32, depth=2, adam_steps=17, lbfgs_steps=0))
        self.assertLess(trained.final_loss, initial.final_loss)

    def test_only_amplitude_curvature_and_moment_penalties_enter_actual_loss(self):
        case = make_case("gaussian", 12)
        common = dict(hidden=32, depth=2, adam_steps=0, lbfgs_steps=0,
                      smooth_weight=0., tail_weight=0.)
        self.assertNotIn("slope_weight", asdict(TrainingConfig()))
        common.update(smooth_weight=1e-7, tail_weight=1e-4)
        result = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field,
                            config=TrainingConfig(**common))
        q = torch.tensor(result.dense_distribution * np.ptp(case.local_field))
        _, curvature = derivative_penalties(q, 1 / 280)
        mse = np.mean((result.spectrum - case.noisy_spectrum)**2)
        x = (case.local_field - case.local_field[0]) / np.ptp(case.local_field)
        moment = (x**2 * result.distribution) @ trapezoid_weights(case.local_field)
        expected_curvature = 1e-7 * result.amplitude**2 * float(curvature)
        self.assertAlmostEqual(result.final_loss, mse + expected_curvature + 1e-4 * moment, places=12)
        self.assertAlmostEqual(result.checkpoint["loss_terms"]["weighted_curvature"], expected_curvature, places=12)
        self.assertAlmostEqual(result.checkpoint["density_metrics"]["moment2"], moment, places=12)
        self.assertAlmostEqual(self.objective_sum(result.checkpoint["loss_terms"]), result.final_loss, places=12)
        self.assertNotIn("weighted_slope", result.history[0])
        self.assertNotIn("weighted_edge", result.history[0])

    def test_stronger_curvature_prior_reduces_physical_curvature_with_fit_tradeoff(self):
        case = make_case("gaussian", 123)
        common = dict(hidden=32, depth=2, adam_steps=300, lbfgs_steps=80,
                      smooth_weight=0., tail_weight=0.)
        plain = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field, seed=123,
                          config=TrainingConfig(**common))
        common["smooth_weight"] = 1e-5
        penalized = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field, seed=123,
                              config=TrainingConfig(**common))
        self.assertLess(penalized.amplitude**2 * penalized.roughness,
                        plain.amplitude**2 * plain.roughness / 2)
        self.assertGreater(penalized.checkpoint["loss_terms"]["physical_mse"],
                           plain.checkpoint["loss_terms"]["physical_mse"])

    def test_moment_and_observable_curvature_prevent_tail_dilution(self):
        """A disjoint smooth tail dilutes q, but cannot dilute A*q's core."""
        x = np.linspace(0, 1, 1001)
        weights = trapezoid_weights(x)
        def bump(a, b):
            values = np.maximum(x - a, 0.)**3 * np.maximum(b - x, 0.)**3
            return values / (values @ weights)
        core, tail = bump(.02, .10), bump(.65, .95)
        mass = .35
        mixed = (1 - mass) * core + mass * tail
        curvature = lambda q: float(derivative_penalties(torch.tensor(q), .001)[1])
        core_curvature, tail_curvature, mixed_curvature = map(curvature, (core, tail, mixed))
        self.assertLess(mixed_curvature, core_curvature)
        amplitude = .01
        compensated = amplitude / (1 - mass)
        self.assertGreater(compensated**2 * mixed_curvature, amplitude**2 * core_curvature)
        self.assertAlmostEqual(compensated**2 * mixed_curvature,
                               amplitude**2 * core_curvature + (compensated * mass)**2 * tail_curvature,
                               delta=1e-9 * amplitude**2 * core_curvature)
        self.assertGreater((x**2 * mixed) @ weights, (x**2 * core) @ weights)
        self.assertAlmostEqual(mixed @ weights, 1., places=12)
        self.assertAlmostEqual((mixed[x >= .5] * weights[x >= .5]).sum(), mass, places=12)
        self.assertEqual(mixed[-1], 0.)  # A zero endpoint alone does not remove the tail.

    def test_unseen_rows_do_not_affect_fit_or_affine_projection(self):
        case = make_case("gaussian", 17)
        training, validation, test = split_spectrum(len(case.field), 32, case.field)
        self.assertFalse(np.any(training & validation))
        self.assertFalse(np.any(training & test))
        self.assertFalse(np.any(validation & test))
        config = TrainingConfig(hidden=32, depth=2, adam_steps=80, lbfgs_steps=25)
        first = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field,
                           train_mask=training, config=config)
        modified = case.noisy_spectrum.copy()
        modified[~training] += 1000.
        second = train_pinn(case.forward_matrix, modified, case.local_field,
                            train_mask=training, config=config)
        np.testing.assert_array_equal(first.distribution, second.distribution)
        np.testing.assert_array_equal(first.spectrum, second.spectrum)

    def test_normalization_positivity_and_checkpoint_roundtrip(self):
        case = make_case("gaussian", 12)
        result = train_pinn(case.forward_matrix, case.noisy_spectrum, case.local_field,
                            config=TrainingConfig(hidden=32, depth=2, adam_steps=120, lbfgs_steps=50))
        self.assertTrue(np.isfinite(result.distribution).all())
        self.assertGreaterEqual(float(result.distribution.min()), 0.)
        self.assertGreaterEqual(float(result.spectrum.min()), 0.)
        self.assertGreaterEqual(result.background, 0.)
        self.assertAlmostEqual(float(result.distribution @ trapezoid_weights(case.local_field)), 1., places=12)
        np.testing.assert_array_equal(result.distribution[[0, -1]], [0., 0.])
        np.testing.assert_array_equal(result.dense_distribution[[0, -1]], [0., 0.])
        self.assertEqual(result.checkpoint["version"], MODEL_VERSION)
        self.assertEqual(result.checkpoint["architecture"], "mlp")
        self.assertEqual(result.checkpoint["endpoint_taper"], "x*(1-x)^2")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            result.save(path)
            grid, density, amplitude, background = load_density(path)
            np.testing.assert_allclose(density, result.distribution, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(amplitude * (build_forward_matrix(case.field, grid) @ density) + background,
                                       result.spectrum, rtol=1e-13, atol=1e-13)
            dense_grid, dense_density, _, _ = load_density(path, result.dense_grid)
            np.testing.assert_allclose(dense_grid, result.dense_grid)
            np.testing.assert_allclose(dense_density, result.dense_distribution, rtol=1e-13, atol=1e-13)
            compatible = dict(result.checkpoint, version="5.0")
            torch.save(compatible, path)
            _, compatible_density, _, _ = load_density(path)
            np.testing.assert_allclose(compatible_density, result.distribution, rtol=1e-13, atol=1e-13)
            old = dict(result.checkpoint, version="4.1.1")
            torch.save(old, path)
            with self.assertRaisesRegex(ValueError, "archived.*code"):
                load_density(path)

    def test_full_and_held_checkpoint_units_and_mlp_roundtrip(self):
        case = make_case("gaussian", 23)
        result, held, (_, _, test) = fit_with_validation(
            case.forward_matrix, 7 * case.noisy_spectrum, case.local_field,
            seed=15, adam_steps=10, lbfgs_steps=5, hidden=32, depth=2, learning_rate=.003,
            smooth_weight=1e-8, tail_weight=1e-4, field=case.field, spline_weight=0., restarts=1)
        self.assertTrue(np.all(held >= 0))
        self.assertEqual(len(result.checkpoint["validation"]["candidates"]), 1)
        self.assertAlmostEqual(self.objective_sum(result.checkpoint["loss_terms"]), result.final_loss, places=12)
        held_checkpoint = result.checkpoint["heldout_model"]
        expected_mse = float(np.mean((held[~test] - 7 * case.noisy_spectrum[~test])**2))
        self.assertAlmostEqual(held_checkpoint["loss_terms"]["physical_mse"], expected_mse, places=12)
        self.assertEqual(held_checkpoint["config"], result.checkpoint["config"])
        scale = result.checkpoint["validation"]["training_scale"]
        self.assertAlmostEqual(held_checkpoint["config"]["smooth_weight"], 1e-8, places=18)
        self.assertAlmostEqual(held_checkpoint["config"]["tail_weight"], 1e-4 * scale**2, places=18)
        for checkpoint in (result.checkpoint, held_checkpoint):
            x = (case.local_field - case.local_field[0]) / np.ptp(case.local_field)
            model = DistributionNet(hidden=32, depth=2).double()
            model.load_state_dict(checkpoint["state_dict"])
            with torch.no_grad():
                raw = model(torch.tensor((2 * x - 1)[:, None])) * torch.tensor(x * (1 - x)**2)
                normalizer = raw @ torch.tensor(trapezoid_weights(case.local_field))
                xd = np.linspace(0, 1, 281)
                q = model(torch.tensor((2 * xd - 1)[:, None])) * torch.tensor(xd * (1 - xd)**2)
                q = q / normalizer * np.ptp(case.local_field)
            curvature = float(np.mean(checkpoint["regularization"]["weights"]*(np.diff(q.numpy(),n=2)*280**2)**2))
            self.assertAlmostEqual(checkpoint["loss_terms"]["weighted_curvature"],
                                   1e-8 * checkpoint["amplitude"]**2 * curvature, places=12)
            self.assertAlmostEqual(checkpoint["loss_terms"]["weighted_tail"],
                                   1e-4 * scale**2 * checkpoint["density_metrics"]["moment2"], places=12)
            for history in checkpoint["history"]:
                self.assertAlmostEqual(history["loss"], history["data_mse"] + history["weighted_curvature"]
                                       + history["weighted_tail"], places=12)
                self.assertAlmostEqual(history["weighted_tail"],
                                       checkpoint["config"]["tail_weight"] * history["moment2"], places=12)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mlp.pt"
            result.save(path)
            grid, density, amplitude, background = load_density(path)
            np.testing.assert_allclose(amplitude * (case.forward_matrix @ density) + background, result.spectrum)

    def test_plain_architecture_search_grids_and_report_are_consistent(self):
        from argparse import ArgumentParser
        from .run_benchmark import add_training_arguments, loss_table, report_header, selection_row
        case = make_case("gaussian", 23)
        result, _, _ = fit_with_validation(
            case.forward_matrix, case.noisy_spectrum, case.local_field, seed=15,
            adam_steps=0, lbfgs_steps=0, restarts=1)
        validation = result.checkpoint["validation"]
        self.assertEqual(len(validation["architecture_candidates"]),
                         len(ARCHITECTURE_CANDIDATES) * len(LEARNING_RATE_CANDIDATES))
        self.assertEqual(len(validation["search_grids"]), 2)
        self.assertEqual(len(validation["candidates"]), 2 * len(CURVATURE_CANDIDATES) * len(TAIL_CANDIDATES))
        for grid in validation["search_grids"]:
            self.assertEqual(grid["curvature_candidates"], CURVATURE_CANDIDATES)
            self.assertEqual(grid["tail_candidates"], TAIL_CANDIDATES)
        self.assertIn(0., TAIL_CANDIDATES)
        self.assertTrue(all(value > 0 for value in CURVATURE_CANDIDATES))
        parser = ArgumentParser()
        add_training_arguments(parser)
        args = parser.parse_args([])
        self.assertTrue(args.anchor_center)
        self.assertFalse(parser.parse_args(["--no-center-anchor"]).anchor_center)
        header = "\n".join(report_header("test", args, "start", [], [], "test"))
        self.assertRegex(header, r"(?i)одна (?:MLP|сеть)")
        self.assertNotIn("signal MLP", header)
        self.assertIn("lambda_tail=", header)
        self.assertIn("(32, 2)", header)
        table = "\n".join(loss_table([{"name": "gaussian", **selection_row(result)}]))
        self.assertIn("Фактически проверенные сетки весов", table)
        self.assertIn(", ".join(f"{v:.6g}" for v in CURVATURE_CANDIDATES), table)
        self.assertIn("λ₂·A²·curvature", table)

    def test_test_intensity_and_true_density_do_not_affect_model_selection_or_held_fit(self):
        case = make_case("gaussian", 17)
        kwargs = dict(seed=32, adam_steps=3, lbfgs_steps=0, hidden=32, depth=2,
                      learning_rate=.003, smooth_weight=1e-8, tail_weight=1e-4, field=case.field,
                      spline_weight=.1, spline_smoothing=0., spline_points=31, restarts=3)
        first, held, (_, _, test) = fit_with_validation(case.forward_matrix, case.noisy_spectrum,
                                                       case.local_field, **kwargs)
        modified = case.noisy_spectrum.copy()
        modified[test] += 1000.
        case.distribution[:] = 1000.  # Ground truth is diagnostic data, never an inversion input.
        second, held_modified, _ = fit_with_validation(case.forward_matrix, modified,
                                                      case.local_field, **kwargs)
        self.assertTrue(first.checkpoint["validation"]["center_anchor"])
        self.assertEqual(first.checkpoint["validation"]["chosen"], second.checkpoint["validation"]["chosen"])
        self.assertEqual(first.checkpoint["validation"]["candidates"], second.checkpoint["validation"]["candidates"])
        self.assertEqual(first.checkpoint["validation"]["architecture_candidates"],
                         second.checkpoint["validation"]["architecture_candidates"])
        np.testing.assert_array_equal(held, held_modified)
        for name, value in first.checkpoint["heldout_model"]["state_dict"].items():
            torch.testing.assert_close(value, second.checkpoint["heldout_model"]["state_dict"][name],
                                       rtol=0., atol=0.)

    def test_center_anchor_preserves_test_membership_and_split_counts(self):
        states, swaps = set(), 0
        for n in (15, 27, 111, 112):
            field = np.linspace(.5, .95, n)
            for seed in (*range(16), 2026):
                with self.subTest(points=n, seed=seed):
                    before = split_spectrum(n, seed)
                    original_field = field.copy()
                    after = split_spectrum(n, seed, field)
                    np.testing.assert_array_equal(field, original_field)
                    np.testing.assert_array_equal(before[2], after[2])
                    self.assertEqual([int(mask.sum()) for mask in before], [int(mask.sum()) for mask in after])
                    np.testing.assert_array_equal(sum(mask.astype(int) for mask in after), np.ones(n, dtype=int))
                    nearest = int(np.argmin(abs(field - LARMOR_FIELD)))
                    states.add("test" if before[2][nearest] else "validation" if before[1][nearest] else "training")
                    available = np.flatnonzero(~before[2])
                    anchor = available[np.argmin(abs(field[available] - LARMOR_FIELD))]
                    self.assertTrue(after[0][anchor])
                    self.assertFalse(after[1][anchor])
                    self.assertFalse(after[2][anchor])
                    if before[1][anchor]:
                        swaps += 1
                        self.assertEqual(np.count_nonzero(before[0] ^ after[0]), 2)
                        self.assertEqual(np.count_nonzero(before[1] ^ after[1]), 2)
                        removed = np.flatnonzero(before[0] & ~after[0])
                        self.assertEqual(len(removed), 1)
                        self.assertTrue(after[1][removed[0]])
                    else:
                        for original, unchanged in zip(before, after):
                            np.testing.assert_array_equal(original, unchanged)
        self.assertEqual(states, {"training", "validation", "test"})
        self.assertGreater(swaps, 0)

    def test_center_anchor_depends_on_coordinates_and_no_field_retains_legacy_masks(self):
        self.assertEqual(LARMOR_FIELD, nmr_kernel.__defaults__[0])
        # Frozen v5.0 fixture checks historical membership independently of
        # the new anchor implementation and covers the n%5 remainder too.
        expected = (
            [0, 2, 4, 7, 8, 9, 10, 13, 14, 16, 17, 19, 20, 21, 22, 25, 26],
            [3, 5, 11, 15, 23],
            [1, 6, 12, 18, 24],
        )
        legacy = split_spectrum(27, 2026)
        for mask, indices in zip(legacy, expected):
            self.assertEqual(np.flatnonzero(mask).tolist(), indices)
        for index in (3, 5, 11, 15, 23):
            # Move the physically central coordinate to different validation
            # indices without supplying any measured intensity.
            field = LARMOR_FIELD + (np.arange(27) - index) * .01
            training, validation, test = split_spectrum(27, 2026, field)
            self.assertTrue(training[index])
            self.assertFalse(validation[index])
            np.testing.assert_array_equal(test, legacy[2])

    def test_center_anchor_rejects_invalid_field_coordinates(self):
        field = np.linspace(.5, .95, 27)
        nonfinite = field.copy()
        nonfinite[13] = np.nan
        infinite = field.copy()
        infinite[13] = np.inf
        repeated = field.copy()
        repeated[13] = repeated[12]
        zero = field.copy()
        zero[0] = 0.
        for label, invalid in (
            ("short", field[:-1]), ("long", np.r_[field, 1.]), ("matrix", field[:, None]),
            ("scalar", np.array(.725)), ("nan", nonfinite), ("inf", infinite),
            ("reversed", field[::-1]), ("duplicate", repeated),
            ("negative", field - 1.), ("zero", zero),
        ):
            with self.subTest(input=label), self.assertRaises(ValueError):
                split_spectrum(27, 2026, invalid)
            with self.subTest(fit_input=label), patch("pinn.train.train_pinn") as fitter:
                with self.assertRaises(ValueError):
                    fit_with_validation(np.ones((27, 70)), np.ones(27), np.linspace(1e-6, .2, 70),
                                        seed=2026, adam_steps=0, lbfgs_steps=0, field=invalid)
                fitter.assert_not_called()

    def test_center_anchor_can_be_disabled_without_changing_legacy_fit(self):
        case = make_case("gaussian", 17)
        # Select a deterministic seed that exercises the validation->train swap.
        for seed in range(100):
            _, validation, test = split_spectrum(len(case.field), seed)
            available = np.flatnonzero(~test)
            anchor = available[np.argmin(abs(case.field[available] - LARMOR_FIELD))]
            if validation[anchor]:
                break
        else:
            self.fail("No validation-center seed found for the anchor regression")
        kwargs = dict(seed=seed, adam_steps=0, lbfgs_steps=0, hidden=32, depth=2,
                      learning_rate=.003, smooth_weight=1e-8, tail_weight=1e-4, spline_weight=0., restarts=1)
        legacy, legacy_held, legacy_masks = fit_with_validation(
            case.forward_matrix, case.noisy_spectrum, case.local_field, **kwargs)
        disabled, disabled_held, disabled_masks = fit_with_validation(
            case.forward_matrix, case.noisy_spectrum, case.local_field,
            field=case.field, anchor_center=False, **kwargs)
        anchored, _, anchored_masks = fit_with_validation(
            case.forward_matrix, case.noisy_spectrum, case.local_field, field=case.field, **kwargs)
        for first, second, expected in zip(legacy_masks, disabled_masks, split_spectrum(len(case.field), seed)):
            np.testing.assert_array_equal(first, expected)
            np.testing.assert_array_equal(second, expected)
        self.assertFalse(legacy.checkpoint["validation"]["center_anchor"])
        self.assertFalse(disabled.checkpoint["validation"]["center_anchor"])
        self.assertTrue(anchored.checkpoint["validation"]["center_anchor"])
        np.testing.assert_array_equal(legacy_held, disabled_held)
        np.testing.assert_array_equal(legacy.distribution, disabled.distribution)
        np.testing.assert_array_equal(legacy_masks[2], anchored_masks[2])
        self.assertFalse(np.array_equal(legacy_masks[0], anchored_masks[0]))

    def test_interrupted_real_run_replaces_stale_report_and_summary(self):
        from . import benchmark_real
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "report.md").write_text("STALE REPORT", encoding="utf-8")
            with patch.object(sys, "argv", ["benchmark_real", "--temperatures", "8.5", "--output", folder]), \
                 patch.object(benchmark_real, "compare_spectrum", side_effect=RuntimeError("test interruption")):
                with self.assertRaises(RuntimeError):
                    benchmark_real.main()
            report = (output / "report.md").read_text(encoding="utf-8")
            self.assertNotIn("STALE REPORT", report)
            self.assertIn("RuntimeError", report)
            self.assertIn("Готово 0/1", report)
            self.assertIn("(32, 2)", report)
            self.assertTrue((output / "rmse_by_temperature.png").exists())

    def test_partial_real_report_retains_completed_case_on_failure(self):
        from . import benchmark_real
        original_compare = benchmark_real.compare_spectrum
        calls = 0
        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("second case interrupted")
            return original_compare(*args, **kwargs)
        with tempfile.TemporaryDirectory() as folder:
            arguments = ["benchmark_real", "--temperatures", "8.5", "9", "--output", folder,
                         "--adam-steps", "0", "--lbfgs-steps", "0", "--pretrain-steps", "0", "--hidden", "32", "--depth", "2",
                         "--learning-rate", ".003", "--smooth-weight", "1e-8", "--tail-weight", "0"]
            with patch.object(sys, "argv", arguments), patch.object(benchmark_real, "compare_spectrum", side_effect=fail_second):
                with self.assertRaises(RuntimeError):
                    benchmark_real.main()
            report = (Path(folder) / "report.md").read_text(encoding="utf-8")
            self.assertIn("Готово 1/2", report)
            self.assertIn("RuntimeError", report)
            self.assertRegex(report, r"MLP \(2 x 32, tanh, (?:linear|log) input, (?:exp|softplus) output\)")
            self.assertEqual({p.name for p in Path(folder).iterdir()},
                             {"8.50K.png", "8.50K_diagnostics.png", "report.md", "rmse_by_temperature.png"})


    def test_curvature_quadrature_resolves_narrow_gaussians_without_phase_bias(self):
        from .train import curvature_sites
        sites, weights = curvature_sites(280)
        self.assertEqual(len(sites), 560)
        self.assertTrue(np.all(np.diff(sites) > 0.))
        self.assertAlmostEqual(float(weights.sum()), 1., places=12)
        # For a unit-mass Gaussian on the real line, integral(q''**2) is
        # exactly 3/(8*sqrt(pi)*sigma**5). These centres make boundary tails
        # negligible, while changing phase relative to the collocation grid.
        for sigma in (.008, .005, .003):
            exact = 3 / (8*np.sqrt(np.pi)*sigma**5)
            for center in (.37, .39, .41):
                with self.subTest(sigma=sigma, center=center):
                    z = (sites-center)/sigma
                    q = np.exp(-.5*z*z)/(np.sqrt(2*np.pi)*sigma)
                    second = (z*z-1)*q/sigma**2
                    ratio = float(weights @ second**2 / exact)
                    self.assertAlmostEqual(ratio, 1., delta=.01)

    def test_continuous_curvature_matches_narrow_analytic_gaussian(self):
        from .train import continuous_curvature

        class GaussianRaw(torch.nn.Module):
            def __init__(self, center, sigma):
                super().__init__()
                self.center, self.sigma = center, sigma
                self.scale = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))

            def forward(self, z):
                x = (z[:, 0]+1)/2
                q = torch.exp(-.5*((x-self.center)/self.sigma)**2+self.scale)
                q = q/(np.sqrt(2*np.pi)*self.sigma)
                # The production curvature routine multiplies by this taper.
                return q/(x*(1-x)**2)

        cfg = TrainingConfig(dense_points=281, coordinate="linear")
        for center in (.37, .39, .41):
            with self.subTest(center=center):
                model = GaussianRaw(center, .003)
                # Preserve the differentiable normalization in the real path:
                # changing raw scale must not change normalized curvature.
                normalizer = torch.exp(model.scale)
                weighted, raw = continuous_curvature(model, normalizer, 1., cfg, np.ones(279))
                exact = 3/(8*np.sqrt(np.pi)*.003**5)
                self.assertAlmostEqual(float(raw.detach())/exact, 1., delta=.01)
                self.assertEqual(float(weighted.detach()), float(raw.detach()))
                (weighted/exact).backward()
                self.assertAlmostEqual(float(model.scale.grad), 0., delta=1e-12)


class ReliableSelectionTests(unittest.TestCase):
    """Coordinate-only stability checks; no training or TEST-label tuning."""

    def test_v99_discrepancy_allows_smoothing_but_rejects_underfit(self):
        from .train import discrepancy_selection
        rows=[dict(fit_mse=.001,fit_se=.0003,train_mse=.00001,prediction_spread=.01,
                   shape_curvature=1e8,stability=.001),
              dict(fit_mse=.0011,fit_se=.0003,train_mse=.00002,prediction_spread=.001,
                   shape_curvature=1e4,stability=.001),
              dict(fit_mse=.0009,fit_se=.0003,train_mse=.0003,prediction_spread=0.,
                   shape_curvature=1.,stability=0.)]
        winner,decision=discrepancy_selection(rows,noise_variance=.00001,model_variance=.000001)
        self.assertEqual(winner,1)
        self.assertEqual(decision["train_eligible"],[0,1])
        self.assertEqual(decision["fit_eligible"],[0,1])
        self.assertAlmostEqual(decision["train_threshold"],.000091,places=12)

    def test_v99_discrepancy_cannot_license_arbitrary_fit_degradation(self):
        from .train import discrepancy_selection
        rows=[dict(fit_mse=.001,fit_se=100.,train_mse=.00001,prediction_spread=.01,
                   shape_curvature=1e8,stability=.001),
              dict(fit_mse=.05,fit_se=100.,train_mse=.00001,prediction_spread=0.,
                   shape_curvature=1.,stability=0.)]
        winner,decision=discrepancy_selection(rows,noise_variance=.00001)
        self.assertEqual(winner,0)
        self.assertEqual(decision["fit_eligible"],[0])
        self.assertAlmostEqual(decision["fit_threshold"],.002,places=12)

    def test_v99_discrepancy_does_not_veto_smooth_noise_compatible_shape_by_spread(self):
        from .train import discrepancy_selection
        rows=[dict(fit_mse=1e-5,fit_se=1e-6,train_mse=1e-5,prediction_spread=0.,
                   shape_curvature=1e9,stability=0.),
              dict(fit_mse=2e-5,fit_se=1e-6,train_mse=2e-5,prediction_spread=.03,
                   shape_curvature=1e4,stability=.03)]
        winner,decision=discrepancy_selection(rows,noise_variance=2.5e-5)
        self.assertEqual(winner,1)
        self.assertTrue(decision["stability_is_diagnostic"])
        self.assertEqual(decision["fit_eligible"],[0,1])

    def test_prediction_spread_is_population_standard_deviation(self):
        from .train import prediction_spread
        profiles = np.array([[1., 2., 5.], [3., 2., 1.]])
        self.assertEqual(prediction_spread(profiles), 2.)
        self.assertEqual(prediction_spread(profiles[:1]), 0.)
        np.testing.assert_array_equal(profiles, [[1., 2., 5.], [3., 2., 1.]])

    def test_dense_density_mass_error_detects_quadrature_aliasing(self):
        from .train import density_mass_error
        grid = np.linspace(0., 1., 101)
        self.assertAlmostEqual(density_mass_error(np.ones_like(grid), grid), 0.)
        self.assertAlmostEqual(density_mass_error(1.25*np.ones_like(grid), grid), .25)

    def test_small_wasserstein_does_not_imply_stable_physical_prediction(self):
        from .train import density_wasserstein, prediction_spread
        grid = np.linspace(1e-6, .2, 4001)
        weights = trapezoid_weights(grid)

        def normalise(values):
            return values / (values @ weights)

        broad = normalise(np.exp(-.5*((grid-.06)/.01)**2))
        first = .99*broad + .01*normalise(np.exp(-.5*((grid-.003)/.0005)**2))
        second = .99*broad + .01*normalise(np.exp(-.5*((grid-.018)/.0005)**2))
        # A coordinate-only evaluation, not an observed or held-out label.
        matrix = build_cell_integrated_matrix(np.array([LARMOR_FIELD]), grid)
        predicted = np.stack((matrix @ first, matrix @ second))
        relative_w1 = density_wasserstein(first, second, grid) / np.ptp(grid)
        self.assertLess(relative_w1, .001)
        self.assertGreater(prediction_spread(predicted / predicted.max()), .05)

    def test_reliable_selection_uses_stability_among_near_equal_fits(self):
        from .train import reliable_selection
        rows = [dict(fit_mse=.0001, fit_se=.00001, prediction_spread=.08, fit_points=50,
                     shape_curvature=1., stability=0., parameters=100),
                dict(fit_mse=.000101, prediction_spread=.001, fit_points=50,
                     shape_curvature=100., stability=0., parameters=100)]
        winner, decision = reliable_selection(rows, noise_variance=1e-6, model_variance=4e-6)
        self.assertEqual(winner, 1)
        self.assertEqual(decision["fit_eligible"], [0, 1])

    def test_reliable_selection_cannot_trade_fifty_times_worse_fit_for_spread(self):
        from .train import reliable_selection
        rows = [dict(fit_mse=.0001, fit_se=.00001, prediction_spread=.10, fit_points=50,
                     shape_curvature=100., stability=.005),
                dict(fit_mse=.005, prediction_spread=.001, fit_points=50,
                     shape_curvature=1., stability=.001)]
        winner, decision = reliable_selection(rows, noise_variance=1e-6, model_variance=4e-6)
        self.assertEqual(winner, 0)
        self.assertEqual(decision["fit_eligible"], [0])

    def test_reliable_selection_keeps_mass_mismatch_as_selected_model_diagnostic(self):
        from .train import reliable_selection
        rows = [dict(fit_mse=1e-8, prediction_spread=0., mass_error=.2,
                     fit_points=50, shape_curvature=1., stability=0.),
                dict(fit_mse=.001, prediction_spread=0., mass_error=.005,
                     fit_points=50, shape_curvature=100., stability=0.)]
        winner, decision = reliable_selection(rows)
        self.assertEqual(winner, 0)
        self.assertFalse(decision["mass_resolved"])
        self.assertEqual(decision["mass_threshold"], .02)

    def test_reliable_selection_has_no_fit_discontinuity_at_two_percent_mass_error(self):
        from .train import reliable_selection
        rows = [dict(fit_mse=.0001, prediction_spread=0., mass_error=.01999,
                     fit_points=50, shape_curvature=100., stability=0.),
                dict(fit_mse=.005, prediction_spread=0., mass_error=.01999,
                     fit_points=50, shape_curvature=1., stability=0.)]
        for mass_error in (.01999, .02001, .2):
            with self.subTest(mass_error=mass_error):
                rows[0]["mass_error"] = mass_error
                winner, decision = reliable_selection(rows)
                self.assertEqual(winner, 0)
                self.assertEqual(decision["mass_resolved"], mass_error <= .02)
                self.assertEqual(decision["mass_threshold"], .02)

    def test_reliable_selection_caps_large_residual_se_by_measurement_noise(self):
        from .train import reliable_selection
        rows = [dict(fit_mse=.001, fit_se=100., prediction_spread=.1, fit_points=50,
                     shape_curvature=100., stability=.01),
                dict(fit_mse=.003, prediction_spread=0., fit_points=50,
                     shape_curvature=1., stability=0.)]
        winner, decision = reliable_selection(rows, noise_variance=1e-6, model_variance=4e-6)
        self.assertEqual(winner, 0)
        self.assertEqual(decision["fit_eligible"], [0])
        self.assertAlmostEqual(decision["fit_threshold"], .001 + 4e-6 + 1e-6*np.sqrt(2/50), places=12)

    def test_reliable_selection_does_not_use_inflated_noise_as_absolute_fit_floor(self):
        from .train import reliable_selection
        rows = [dict(fit_mse=.0001, prediction_spread=.1, fit_points=50,
                     shape_curvature=100., stability=.01),
                dict(fit_mse=.005, prediction_spread=0., fit_points=50,
                     shape_curvature=1., stability=0.)]
        winner, decision = reliable_selection(rows, noise_variance=.1)
        self.assertEqual(winner, 0)
        self.assertEqual(decision["fit_eligible"], [0])
        self.assertAlmostEqual(decision["fit_threshold"], .0001, places=12)

    def test_reliable_selection_keeps_cdf_stability_gate(self):
        from .train import reliable_selection
        rows = [dict(fit_mse=.001, prediction_spread=.001, fit_points=50,
                     shape_curvature=1., stability=.05, parameters=100),
                dict(fit_mse=.001, prediction_spread=.001, fit_points=50,
                     shape_curvature=100., stability=.002, parameters=100)]
        winner, _ = reliable_selection(rows, model_variance=1e-5)
        self.assertEqual(winner, 1)

    def test_unresolved_mass_diagnostic_does_not_replace_fit_selection(self):
        from .train import reliable_selection
        rows = [dict(fit_mse=.002, prediction_spread=0., mass_error=.1,
                     fit_points=50, shape_curvature=100., stability=0.),
                dict(fit_mse=1e-8, prediction_spread=0., mass_error=.2,
                     fit_points=50, shape_curvature=1., stability=0.)]
        winner, decision = reliable_selection(rows)
        self.assertEqual(winner, 1)
        self.assertFalse(decision["mass_resolved"])
        self.assertEqual(decision["mass_threshold"], .02)

    def test_refit_selection_preserves_lower_complete_objective(self):
        from .train import refit_selection
        rows = [dict(kind="warm", loss=.0011, fit_mse=.00010,
                     shape_curvature=10., stability=.02),
                dict(kind="fresh", loss=.0012, fit_mse=.00011,
                     shape_curvature=1., stability=0.),
                dict(kind="failed", loss=np.nan, fit_mse=0.,
                     shape_curvature=0., stability=0.)]
        winner, _ = refit_selection(rows)
        self.assertEqual(winner, 0)
        rows[1]["loss"] = .001
        winner, _ = refit_selection(rows)
        self.assertEqual(winner, 1)

    def test_refit_selection_preserves_same_loss_minimum_across_mass_threshold(self):
        from .train import refit_selection
        rows = [dict(kind="warm", loss=.00011, mass_error=.02001),
                dict(kind="fresh", loss=.0051, mass_error=.01999),
                dict(kind="failed", loss=np.nan, mass_error=0.)]
        winner, decision = refit_selection(rows)
        self.assertEqual(winner, 0)
        self.assertFalse(decision["mass_resolved"])
        rows[0]["mass_error"] = .01999
        winner, decision = refit_selection(rows)
        self.assertEqual(winner, 0)
        self.assertTrue(decision["mass_resolved"])


if __name__ == "__main__":
    unittest.main()
