"""Run Stage 3 candidates on shared training folds and confirm one proposal."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from models import incremental_r2
from stages.stage1_moeprs import MoEPRS


def _correlation(a, b):
    if np.std(a) > 1e-12 and np.std(b) > 1e-12:
        return float(np.corrcoef(a, b)[0, 1])
    return 0.0


class FrozenMoE:
    """MoEPRS with the same input handling as the Stage 2 incumbent.

    The fixed scores and covariates enter unchanged, as per what we had in Stage 2. Stage 1
    outputs already put the scores on the chosen scale.
    """

    def __init__(self, config):
        self.config = config

    def fit(self, S, C, y):
        self.model = MoEPRS(**self.config).fit(S, C, y)
        return self

    def predict(self, S, C):
        return self.model.predict(S, C)

    def genetic(self, S, C):
        weights = self.model.mixing(C)
        expert_scores = self.model._expert_basis(S)
        return (weights * expert_scores * self.model.gamma).sum(axis=1)


class TrainingCVEvaluator:
    BASELINE = {"n_pc": 10, "l2_gate": 0.01, "gate": "linear", "expert": "linear"}
    PC_COUNTS = (2, 3, 5, 10)
    PENALTIES = (0.001, 0.01, 0.1, 1.0)
    GATES = ('linear', 'quadratic')
    EXPERTS = ('linear', 'power')

    def __init__(self, dataset, budget=12, seed=0):
        if type(budget) is not int or not 1 <= budget <= 12:
            raise ValueError('Candidate budget must be an integer from 1 to 12')
        self.d = dataset
        self.budget = budget
        self.seed = seed
        self.used = 0
        self.fit_count = 0
        self.records = {}
        self.predictions = {}
        self.finalized = False

        self.S, _, self.C, self.y, _ = dataset.part('train')
        self.folds = list(KFold(3, shuffle=True, random_state=seed).split(self.y))
        baseline = self.evaluate(reason='Required Stage 2 baseline')
        self.baseline_name = baseline['name']

    def evaluate(self, n_pc=10, l2_gate=0.01, gate='linear', expert='linear', reason=''):
        if self.finalized:
            raise RuntimeError('Search is finalized')
        if type(n_pc) is not int or n_pc not in self.PC_COUNTS or l2_gate not in self.PENALTIES:
            raise ValueError('Unsupported gate setting')
        if gate not in self.GATES or expert not in self.EXPERTS:
            raise ValueError('Unsupported family')

        config = dict(n_pc=n_pc, l2_gate=l2_gate, gate=gate, expert=expert)
        name = f'pc{n_pc}_l2{l2_gate:g}_{gate}_{expert}'
        if name in self.records:
            return self.records[name]
        if self.used >= self.budget:
            raise RuntimeError('Candidate budget exhausted')

        self.used += 1
        started = time.monotonic()
        prediction = np.empty(len(self.y))
        genetic = np.empty(len(self.y))
        try:
            for fit, held_out in self.folds:
                self.fit_count += 1
                model = FrozenMoE(config).fit(self.S[fit], self.C[fit], self.y[fit])
                scores, covariates = self.S[held_out], self.C[held_out]
                prediction[held_out] = model.predict(scores, covariates)
                genetic[held_out] = model.genetic(scores, covariates)

            if not (np.isfinite(prediction).all() and np.isfinite(genetic).all()):
                raise ValueError('Nonfinite predictions')

            record = {'name': name, 'ok': True, 'config': config, 'reason': reason}
            record.update(self._diagnostics(prediction, genetic))
            self.predictions[name] = prediction
        except Exception as exc:
            if not self.predictions:
                raise RuntimeError('Baseline fitting failed') from exc
            record = {'name': name, 'ok': False, 'config': config, 'reason': reason, 'error': str(exc)}

        record.update(
            seconds=time.monotonic() - started,
            candidate_evaluations_used=self.used,
            total_fit_attempts=self.fit_count,
        )
        self.records[name] = record
        return record

    def _diagnostics(self, prediction, genetic):
        baseline = next(iter(self.predictions.values()), prediction)
        residual = self.y - prediction
        squared_error = residual ** 2
        gain = (self.y - baseline) ** 2 - squared_error
        pc1 = self.C[:, 2]
        low, high = np.quantile(pc1, [1 / 3, 2 / 3])
        regions = (pc1 <= low, (pc1 > low) & (pc1 <= high), pc1 > high)

        terciles = []
        for mask in regions:
            region = {'n': int(mask.sum())}
            if region['n']:
                region['mse'] = float(squared_error[mask].mean())
                region['paired_mse_gain'] = float(gain[mask].mean())
            terciles.append(region)

        centered_pc1 = pc1 - pc1.mean()
        return {

            'oof_incremental_r2': float(incremental_r2(self.y, prediction, self.C)),
            'oof_mse': float(squared_error.mean()),
            'paired_mse_gain': float(gain.mean()),
            'conditional_gain_se': float(gain.std(ddof=1) / np.sqrt(len(gain))),
            'fold_mse_gains': [float(gain[held_out].mean()) for _, held_out in self.folds],
            'residual_pc1_correlation': _correlation(residual, pc1),
            'residual_genetic_squared_correlation': _correlation(residual, genetic ** 2),
            'pc1_terciles': terciles,

            'residual_prs_pc1_correlations': [
                _correlation(residual, (score - score.mean()) * centered_pc1)
                for score in self.S.T
            ],
        }

    def history(self):
        return {'experiments': list(self.records.values()), 'remaining': self.budget - self.used}

    def finalize(self, name, out, *, metadata=None):

        if self.finalized:
            raise RuntimeError('Confirmation is available only once')

        if name not in self.predictions:
            raise ValueError('Choose an evaluated successful candidate')

        started = time.monotonic()
        self.finalized = True
        out = Path(out)

        out.mkdir(parents=True, exist_ok=True)
        train_scores, _, train_covariates, train_y, _ = self.d.part('train')
        val_scores, _, val_covariates, val_y, val_ids = self.d.part('val')
        test_scores, _, test_covariates, _, test_ids = self.d.part('test')

        final_models = {}
        metrics = {}
        validation_predictions = {}
        search_fits = self.fit_count
        candidates = [self.baseline_name]

        if name != self.baseline_name:
            candidates.append(name)
        for candidate in candidates:
            self.fit_count += 1
            config = self.records[candidate]['config']
            model = FrozenMoE(config).fit(train_scores, train_covariates, train_y)
            prediction = model.predict(val_scores, val_covariates)
            validation_predictions[candidate] = prediction
            metrics[candidate] = {
                'validation_mse': float(np.mean((val_y - prediction) ** 2)),
                'validation_incremental_r2': float(incremental_r2(val_y, prediction, val_covariates)),
            }
            final_models[candidate] = model

        # Predeclared confirmation policy: reject a worse validation MSE.
        chosen = self.baseline_name
        if metrics[name]['validation_mse'] <= metrics[self.baseline_name]['validation_mse']:
            chosen = name

        for label, candidate in [('stage2_moe', self.baseline_name), ('selected', chosen)]:
            validation = pd.DataFrame({'iid': val_ids, 'prediction': validation_predictions[candidate]})
            validation.to_csv(out / f'{label}_validation_predictions.csv', index=False)
            test_prediction = final_models[candidate].predict(test_scores, test_covariates)
            test = pd.DataFrame({'iid': test_ids, 'prediction': test_prediction})
            test.to_csv(out / f'{label}_predictions.csv', index=False)

        result = {
            **(metadata or {}),
            'proposed': name,
            'selected': chosen,
            'baseline': self.baseline_name,
            'confirmation': metrics,
            'confirmation_rule': 'fallback if validation MSE is worse than Stage 2',
            'candidate_budget': self.budget,
            'fold_seed': self.seed,
            'candidate_evaluations': self.used,
            'search_fit_attempts': search_fits,
            'confirmation_fits': self.fit_count - search_fits,
            'fit_attempts': self.fit_count,
            'confirmation_seconds': time.monotonic() - started,
            'experiments': list(self.records.values()),
        }

        pd.json_normalize(result['experiments']).to_csv(out / 'candidates.csv', index=False)
        (out / 'cv_results.json').write_text(json.dumps(result, indent=2))

        return result
