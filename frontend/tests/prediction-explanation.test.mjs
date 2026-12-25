import test from 'node:test';
import assert from 'node:assert/strict';
import { predictionResult } from '../src/inference-utils.js';
import { explainPrediction } from '../src/prediction-explanation.js';

test('explanation follows the model-selected class, runner-up and actual score gap', () => {
  const prediction = predictionResult([.08,.65,.03,.18,.02,.01,.02,.01]);
  const info = explainPrediction(prediction);
  assert.equal(info.selected.key, 'anthracnose');
  assert.equal(info.selected.score, .65);
  assert.equal(info.runnerUp.key, 'brown_blight');
  assert.ok(Math.abs(info.margin - .47) < 1e-9);
});

test('healthy prediction and tied output remain honest', () => {
  const healthy = explainPrediction(predictionResult([0,0,0,0,0,.8,.1,.1]));
  assert.equal(healthy.selected.label, 'Lá khỏe mạnh');
  assert.equal(healthy.runnerUp.score, .1);
  const tie = explainPrediction(predictionResult([.5,.5,0,0,0,0,0,0]));
  assert.equal(tie.margin, 0);
  assert.equal(tie.selected.key, 'algal_leaf');
  assert.equal(tie.runnerUp.key, 'anthracnose');
});

test('missing or invalid output does not produce a fabricated explanation', () => {
  assert.equal(explainPrediction(null), null);
  assert.equal(explainPrediction({ predicted_class: 'healthy', probabilities: { healthy: NaN } }), null);
});
