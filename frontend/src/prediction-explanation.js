import { CLASSES } from './classes.js';

// The explanation is based on the returned class scores, not on invented
// image-specific visual evidence. The prediction itself remains unchanged.
export function explainPrediction(result) {
  const ranked = CLASSES
    .map(({ key, label }) => ({ key, label, score: result?.probabilities?.[key] }))
    .filter(({ score }) => typeof score === 'number' && Number.isFinite(score) && score >= 0 && score <= 1)
    .sort((a, b) => b.score - a.score);
  const selected = ranked.find(item => item.key === result?.predicted_class);
  if (!selected) return null;
  const runnerUp = ranked.find(item => item.key !== selected.key);
  return {
    selected,
    runnerUp,
    margin: runnerUp ? selected.score - runnerUp.score : null
  };
}
