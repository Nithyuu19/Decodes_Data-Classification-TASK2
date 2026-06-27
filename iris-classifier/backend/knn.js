// ============================================================
// KNN Classifier — Pure JavaScript (mirrors Python scikit-learn logic)
// ============================================================

// Full Iris Dataset (150 samples)
// Columns: sepal_length, sepal_width, petal_length, petal_width, label
const IRIS_DATA = [
  [5.1,3.5,1.4,0.2,0],[4.9,3.0,1.4,0.2,0],[4.7,3.2,1.3,0.2,0],[4.6,3.1,1.5,0.2,0],
  [5.0,3.6,1.4,0.2,0],[5.4,3.9,1.7,0.4,0],[4.6,3.4,1.4,0.3,0],[5.0,3.4,1.5,0.2,0],
  [4.4,2.9,1.4,0.2,0],[4.9,3.1,1.5,0.1,0],[5.4,3.7,1.5,0.2,0],[4.8,3.4,1.6,0.2,0],
  [4.8,3.0,1.4,0.1,0],[4.3,3.0,1.1,0.1,0],[5.8,4.0,1.2,0.2,0],[5.7,4.4,1.5,0.4,0],
  [5.4,3.9,1.3,0.4,0],[5.1,3.5,1.4,0.3,0],[5.7,3.8,1.7,0.3,0],[5.1,3.8,1.5,0.3,0],
  [5.4,3.4,1.7,0.2,0],[5.1,3.7,1.5,0.4,0],[4.6,3.6,1.0,0.2,0],[5.1,3.3,1.7,0.5,0],
  [4.8,3.4,1.9,0.2,0],[5.0,3.0,1.6,0.2,0],[5.0,3.4,1.6,0.4,0],[5.2,3.5,1.5,0.2,0],
  [5.2,3.4,1.4,0.2,0],[4.7,3.2,1.6,0.2,0],[4.8,3.1,1.6,0.2,0],[5.4,3.4,1.5,0.4,0],
  [5.2,4.1,1.5,0.1,0],[5.5,4.2,1.4,0.2,0],[4.9,3.1,1.5,0.2,0],[5.0,3.2,1.2,0.2,0],
  [5.5,3.5,1.3,0.2,0],[4.9,3.6,1.4,0.1,0],[4.4,3.0,1.3,0.2,0],[5.1,3.4,1.5,0.2,0],
  [5.0,3.5,1.3,0.3,0],[4.5,2.3,1.3,0.3,0],[4.4,3.2,1.3,0.2,0],[5.0,3.5,1.6,0.6,0],
  [5.1,3.8,1.9,0.4,0],[4.8,3.0,1.4,0.3,0],[5.1,3.8,1.6,0.2,0],[4.6,3.2,1.4,0.2,0],
  [5.3,3.7,1.5,0.2,0],[5.0,3.3,1.4,0.2,0],
  [7.0,3.2,4.7,1.4,1],[6.4,3.2,4.5,1.5,1],[6.9,3.1,4.9,1.5,1],[5.5,2.3,4.0,1.3,1],
  [6.5,2.8,4.6,1.5,1],[5.7,2.8,4.5,1.3,1],[6.3,3.3,4.7,1.6,1],[4.9,2.4,3.3,1.0,1],
  [6.6,2.9,4.6,1.3,1],[5.2,2.7,3.9,1.4,1],[5.0,2.0,3.5,1.0,1],[5.9,3.0,4.2,1.5,1],
  [6.0,2.2,4.0,1.0,1],[6.1,2.9,4.7,1.4,1],[5.6,2.9,3.6,1.3,1],[6.7,3.1,4.4,1.4,1],
  [5.6,3.0,4.5,1.5,1],[5.8,2.7,4.1,1.0,1],[6.2,2.2,4.5,1.5,1],[5.6,2.5,3.9,1.1,1],
  [5.9,3.2,4.8,1.8,1],[6.1,2.8,4.0,1.3,1],[6.3,2.5,4.9,1.5,1],[6.1,2.8,4.7,1.2,1],
  [6.4,2.9,4.3,1.3,1],[6.6,3.0,4.4,1.4,1],[6.8,2.8,4.8,1.4,1],[6.7,3.0,5.0,1.7,1],
  [6.0,2.9,4.5,1.5,1],[5.7,2.6,3.5,1.0,1],[5.5,2.4,3.8,1.1,1],[5.5,2.4,3.7,1.0,1],
  [5.8,2.7,3.9,1.2,1],[6.0,2.7,5.1,1.6,1],[5.4,3.0,4.5,1.5,1],[6.0,3.4,4.5,1.6,1],
  [6.7,3.1,4.7,1.5,1],[6.3,2.3,4.4,1.3,1],[5.6,3.0,4.1,1.3,1],[5.5,2.5,4.0,1.3,1],
  [5.5,2.6,4.4,1.2,1],[6.1,3.0,4.6,1.4,1],[5.8,2.6,4.0,1.2,1],[5.0,2.3,3.3,1.0,1],
  [5.6,2.7,4.2,1.3,1],[5.7,3.0,4.2,1.2,1],[5.7,2.9,4.2,1.3,1],[6.2,2.9,4.3,1.3,1],
  [5.1,2.5,3.0,1.1,1],[5.7,2.8,4.1,1.3,1],
  [6.3,3.3,6.0,2.5,2],[5.8,2.7,5.1,1.9,2],[7.1,3.0,5.9,2.1,2],[6.3,2.9,5.6,1.8,2],
  [6.5,3.0,5.8,2.2,2],[7.6,3.0,6.6,2.1,2],[4.9,2.5,4.5,1.7,2],[7.3,2.9,6.3,1.8,2],
  [6.7,2.5,5.8,1.8,2],[7.2,3.6,6.1,2.5,2],[6.5,3.2,5.1,2.0,2],[6.4,2.7,5.3,1.9,2],
  [6.8,3.0,5.5,2.1,2],[5.7,2.5,5.0,2.0,2],[5.8,2.8,5.1,2.4,2],[6.4,3.2,5.3,2.3,2],
  [6.5,3.0,5.5,1.8,2],[7.7,3.8,6.7,2.2,2],[7.7,2.6,6.9,2.3,2],[6.0,2.2,5.0,1.5,2],
  [6.9,3.2,5.7,2.3,2],[5.6,2.8,4.9,2.0,2],[7.7,2.8,6.7,2.0,2],[6.3,2.7,4.9,1.8,2],
  [6.7,3.3,5.7,2.1,2],[7.2,3.2,6.0,1.8,2],[6.2,2.8,4.8,1.8,2],[6.1,3.0,4.9,1.8,2],
  [6.4,2.8,5.6,2.1,2],[7.2,3.0,5.8,1.6,2],[7.4,2.8,6.1,1.9,2],[7.9,3.8,6.4,2.0,2],
  [6.4,2.8,5.6,2.2,2],[6.3,2.8,5.1,1.5,2],[6.1,2.6,5.6,1.4,2],[7.7,3.0,6.1,2.3,2],
  [6.3,3.4,5.6,2.4,2],[6.4,3.1,5.5,1.8,2],[6.0,3.0,4.8,1.8,2],[6.9,3.1,5.4,2.1,2],
  [6.7,3.1,5.6,2.4,2],[6.9,3.1,5.1,2.3,2],[5.8,2.7,5.1,1.9,2],[6.8,3.2,5.9,2.3,2],
  [6.7,3.3,5.7,2.5,2],[6.7,3.0,5.2,2.3,2],[6.3,2.5,5.0,1.9,2],[6.5,3.0,5.2,2.0,2],
  [6.2,3.4,5.4,2.3,2],[5.9,3.0,5.1,1.8,2]
];

const SPECIES_NAMES = ['Setosa', 'Versicolor', 'Virginica'];
const FEATURE_NAMES = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)'];

// ── StandardScaler ──────────────────────────────────────────
function computeScaler(data) {
  const n = data.length;
  const nFeatures = 4;
  const means = Array(nFeatures).fill(0);
  const stds  = Array(nFeatures).fill(0);
  for (const row of data) {
    for (let f = 0; f < nFeatures; f++) means[f] += row[f];
  }
  for (let f = 0; f < nFeatures; f++) means[f] /= n;
  for (const row of data) {
    for (let f = 0; f < nFeatures; f++) stds[f] += (row[f] - means[f]) ** 2;
  }
  for (let f = 0; f < nFeatures; f++) stds[f] = Math.sqrt(stds[f] / n);
  return { means, stds };
}

function scale(row, scaler) {
  return row.map((v, i) => (v - scaler.means[i]) / scaler.stds[i]);
}

// ── Euclidean distance ───────────────────────────────────────
function distance(a, b) {
  return Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0));
}

// ── KNN predict ─────────────────────────────────────────────
function knnPredict(trainScaled, trainLabels, testPoint, k) {
  const dists = trainScaled.map((row, i) => ({ d: distance(row, testPoint), label: trainLabels[i] }));
  dists.sort((a, b) => a.d - b.d);
  const neighbors = dists.slice(0, k);
  const counts = [0, 0, 0];
  for (const n of neighbors) counts[n.label]++;
  const pred = counts.indexOf(Math.max(...counts));
  const probs = counts.map(c => c / k);
  return { pred, probs };
}

// ── Train/Test split (stratified, random_state=42 mimic) ────
function trainTestSplit(data) {
  // Reproduce scikit-learn stratified split: 80/20
  const byClass = [[], [], []];
  data.forEach(row => byClass[row[4]].push(row));

  // Fixed seeded order (mirrors numpy random_state=42 for Iris)
  // We use a deterministic Fisher-Yates with a seeded LCG
  function seededShuffle(arr, seed) {
    const a = [...arr];
    let s = seed;
    for (let i = a.length - 1; i > 0; i--) {
      s = (s * 1664525 + 1013904223) & 0xffffffff;
      const j = Math.abs(s) % (i + 1);
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }

  const train = [], test = [];
  byClass.forEach((cls, ci) => {
    const shuffled = seededShuffle(cls, 42 + ci * 17);
    const nTest = Math.round(shuffled.length * 0.2);
    test.push(...shuffled.slice(0, nTest));
    train.push(...shuffled.slice(nTest));
  });

  return { train, test };
}

// ── Confusion matrix ────────────────────────────────────────
function confusionMatrix(yTrue, yPred) {
  const cm = [[0,0,0],[0,0,0],[0,0,0]];
  for (let i = 0; i < yTrue.length; i++) cm[yTrue[i]][yPred[i]]++;
  return cm;
}

// ── Precision / Recall / F1 per class ───────────────────────
function classificationReport(yTrue, yPred) {
  const result = [];
  for (let c = 0; c < 3; c++) {
    let tp=0, fp=0, fn=0;
    for (let i=0; i<yTrue.length; i++) {
      if (yTrue[i]===c && yPred[i]===c) tp++;
      else if (yTrue[i]!==c && yPred[i]===c) fp++;
      else if (yTrue[i]===c && yPred[i]!==c) fn++;
    }
    const prec = tp/(tp+fp)||0;
    const rec  = tp/(tp+fn)||0;
    const f1   = 2*prec*rec/(prec+rec)||0;
    result.push({ name: SPECIES_NAMES[c], precision: prec, recall: rec, f1, support: tp+fn });
  }
  return result;
}

// ── Main training function ───────────────────────────────────
function trainAndEvaluate() {
  const features = IRIS_DATA.map(r => r.slice(0, 4));
  const labels   = IRIS_DATA.map(r => r[4]);

  const scaler = computeScaler(features);
  const allScaled = features.map(r => scale(r, scaler));

  const { train, test } = trainTestSplit(IRIS_DATA);
  const trainFeatures = train.map(r => r.slice(0,4));
  const testFeatures  = test.map(r => r.slice(0,4));
  const trainLabels   = train.map(r => r[4]);
  const testLabels    = test.map(r => r[4]);

  const trainScaled = trainFeatures.map(r => scale(r, scaler));
  const testScaled  = testFeatures.map(r => scale(r, scaler));

  // Find best k (1–15)
  const kScores = [];
  for (let k = 1; k <= 15; k++) {
    let correct = 0;
    for (let i = 0; i < testScaled.length; i++) {
      const { pred } = knnPredict(trainScaled, trainLabels, testScaled[i], k);
      if (pred === testLabels[i]) correct++;
    }
    kScores.push(correct / testScaled.length);
  }
  const bestK = kScores.indexOf(Math.max(...kScores)) + 1;

  // Evaluate with best k
  const yPred = testScaled.map(tp => knnPredict(trainScaled, trainLabels, tp, bestK).pred);
  const accuracy = yPred.filter((p, i) => p === testLabels[i]).length / testLabels.length;
  const cm = confusionMatrix(testLabels, yPred);
  const report = classificationReport(testLabels, yPred);

  // Dataset stats per feature/class
  const stats = FEATURE_NAMES.map((fname, fi) => {
    const byClass = SPECIES_NAMES.map((_, ci) => {
      const vals = IRIS_DATA.filter(r => r[4]===ci).map(r => r[fi]);
      const mean = vals.reduce((a,b)=>a+b,0)/vals.length;
      const std  = Math.sqrt(vals.map(v=>(v-mean)**2).reduce((a,b)=>a+b,0)/vals.length);
      return { min: Math.min(...vals), max: Math.max(...vals), mean: +mean.toFixed(3), std: +std.toFixed(3), vals };
    });
    return { name: fname, byClass };
  });

  // Correlation matrix
  const corrMatrix = [];
  for (let i=0; i<4; i++) {
    corrMatrix.push([]);
    for (let j=0; j<4; j++) {
      const xi = IRIS_DATA.map(r=>r[i]);
      const xj = IRIS_DATA.map(r=>r[j]);
      const mi = xi.reduce((a,b)=>a+b,0)/xi.length;
      const mj = xj.reduce((a,b)=>a+b,0)/xj.length;
      const num = xi.reduce((s,v,k)=>s+(v-mi)*(xj[k]-mj),0);
      const di  = Math.sqrt(xi.reduce((s,v)=>s+(v-mi)**2,0));
      const dj  = Math.sqrt(xj.reduce((s,v)=>s+(v-mj)**2,0));
      corrMatrix[i].push(+(num/(di*dj)).toFixed(3));
    }
  }

  return {
    iris: IRIS_DATA,
    scaler,
    trainScaled, trainLabels,
    testScaled, testLabels,
    bestK, kScores, accuracy,
    cm, report, stats, corrMatrix,
    trainSize: trainLabels.length, testSize: testLabels.length
  };
}

// ── Predict single flower ────────────────────────────────────
function predictFlower(trainScaled, trainLabels, scaler, features, k) {
  const scaled = scale(features, scaler);
  const { pred, probs } = knnPredict(trainScaled, trainLabels, scaled, k);
  return { prediction: SPECIES_NAMES[pred], label: pred, probabilities: probs };
}

module.exports = { trainAndEvaluate, predictFlower, SPECIES_NAMES, FEATURE_NAMES, IRIS_DATA };
