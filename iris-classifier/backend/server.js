// ============================================================
// server.js — Iris KNN Classifier Backend (Express)
// Run: node server.js  (or npm start)
// ============================================================

const express = require('express');
const cors    = require('cors');
const path    = require('path');
const { trainAndEvaluate, predictFlower, SPECIES_NAMES, FEATURE_NAMES } = require('./knn');

const app  = express();
const PORT = 3001;

app.use(cors());
app.use(express.json());

// ── Train model once on startup ──────────────────────────────
console.log('\n🌸  Iris KNN Classifier — Server Starting...');
const model = trainAndEvaluate();
console.log(`✔  Model trained  | Best k = ${model.bestK} | Accuracy = ${(model.accuracy*100).toFixed(2)}%`);
console.log(`✔  Train: ${model.trainSize} samples | Test: ${model.testSize} samples\n`);

// ── GET /api/dataset ─────────────────────────────────────────
// Returns: dataset overview, stats, correlation matrix, raw rows
app.get('/api/dataset', (req, res) => {
  const classCounts = [0,1,2].map(c => ({
    name: SPECIES_NAMES[c],
    count: model.iris.filter(r => r[4]===c).length
  }));

  // Build describe-style stats for each feature
  const describe = FEATURE_NAMES.map((fname, fi) => {
    const vals = model.iris.map(r => r[fi]);
    vals.sort((a,b)=>a-b);
    const mean = vals.reduce((a,b)=>a+b,0)/vals.length;
    const std  = Math.sqrt(vals.map(v=>(v-mean)**2).reduce((a,b)=>a+b,0)/vals.length);
    const q1   = vals[Math.floor(vals.length*0.25)];
    const med  = vals[Math.floor(vals.length*0.5)];
    const q3   = vals[Math.floor(vals.length*0.75)];
    return { name: fname, count: vals.length, mean: +mean.toFixed(3), std: +std.toFixed(3),
             min: vals[0], q1, median: med, q3, max: vals[vals.length-1] };
  });

  res.json({
    total: model.iris.length,
    features: 4,
    classes: 3,
    classNames: SPECIES_NAMES,
    featureNames: FEATURE_NAMES,
    classCounts,
    describe,
    corrMatrix: model.corrMatrix,
    // first 10 rows for table display
    preview: model.iris.slice(0,10).map(r => ({
      sepalLength: r[0], sepalWidth: r[1], petalLength: r[2], petalWidth: r[3],
      species: SPECIES_NAMES[r[4]]
    }))
  });
});

// ── GET /api/eda ─────────────────────────────────────────────
// Returns: scatter data, histogram data, box plot data
app.get('/api/eda', (req, res) => {
  const scatter = model.iris.map(r => ({
    sepalLength: r[0], sepalWidth: r[1],
    petalLength: r[2], petalWidth: r[3],
    species: SPECIES_NAMES[r[4]], label: r[4]
  }));

  const histograms = FEATURE_NAMES.map((fname, fi) => ({
    name: fname, values: model.iris.map(r => r[fi])
  }));

  const boxplots = FEATURE_NAMES.map((fname, fi) => ({
    name: fname,
    byClass: SPECIES_NAMES.map((sname, ci) => {
      const vals = model.iris.filter(r=>r[4]===ci).map(r=>r[fi]).sort((a,b)=>a-b);
      const q1   = vals[Math.floor(vals.length*0.25)];
      const med  = vals[Math.floor(vals.length*0.5)];
      const q3   = vals[Math.floor(vals.length*0.75)];
      const iqr  = q3 - q1;
      const whiskerLow  = Math.max(vals[0], q1 - 1.5*iqr);
      const whiskerHigh = Math.min(vals[vals.length-1], q3 + 1.5*iqr);
      const outliers = vals.filter(v => v < whiskerLow || v > whiskerHigh);
      return { name: sname, min: vals[0], q1, median: med, q3, max: vals[vals.length-1],
               whiskerLow, whiskerHigh, outliers };
    })
  }));

  res.json({ scatter, histograms, boxplots, corrMatrix: model.corrMatrix, featureNames: FEATURE_NAMES });
});

// ── GET /api/training ────────────────────────────────────────
// Returns: preprocessing info, k-accuracy curve, best k, accuracy
app.get('/api/training', (req, res) => {
  res.json({
    trainSize: model.trainSize,
    testSize:  model.testSize,
    bestK:     model.bestK,
    kScores:   model.kScores.map((s,i) => ({ k: i+1, accuracy: +s.toFixed(4) })),
    bestAccuracy: model.accuracy,
    scalerMeans: model.scaler.means.map(v => +v.toFixed(4)),
    scalerStds:  model.scaler.stds.map(v => +v.toFixed(4)),
    featureNames: FEATURE_NAMES
  });
});

// ── GET /api/evaluation ──────────────────────────────────────
// Returns: accuracy, confusion matrix, classification report
app.get('/api/evaluation', (req, res) => {
  res.json({
    accuracy:  model.accuracy,
    bestK:     model.bestK,
    cm:        model.cm,
    report:    model.report,
    classNames: SPECIES_NAMES
  });
});

// ── POST /api/predict ────────────────────────────────────────
// Body: { sepalLength, sepalWidth, petalLength, petalWidth }
app.post('/api/predict', (req, res) => {
  const { sepalLength, sepalWidth, petalLength, petalWidth } = req.body;

  // Validation
  const vals = [sepalLength, sepalWidth, petalLength, petalWidth];
  if (vals.some(v => v === undefined || v === null || isNaN(Number(v)))) {
    return res.status(400).json({ error: 'All four feature values are required and must be numbers.' });
  }
  const features = vals.map(Number);
  const ranges = [[4.3,7.9],[2.0,4.4],[1.0,6.9],[0.1,2.5]];
  for (let i=0; i<4; i++) {
    if (features[i] < ranges[i][0] || features[i] > ranges[i][1]) {
      return res.status(400).json({
        error: `${FEATURE_NAMES[i]} should be between ${ranges[i][0]} and ${ranges[i][1]} cm.`
      });
    }
  }

  const result = predictFlower(
    model.trainScaled, model.trainLabels, model.scaler, features, model.bestK
  );
  res.json({ ...result, features, featureNames: FEATURE_NAMES });
});

// ── GET /api/report ──────────────────────────────────────────
// Returns: full text summary report (mirrors .txt file)
app.get('/api/report', (req, res) => {
  const { accuracy, bestK, report, cm } = model;
  const line = '='.repeat(60);
  let txt = `${line}\n  PROJECT 2: DATA CLASSIFICATION USING AI\n  Iris Flower Dataset — KNN Classifier Report\n${line}\n\n`;
  txt += `Dataset         : Iris Flower (Scikit-Learn)\nTotal Samples   : 150\nFeatures        : 4 (sepal/petal length & width)\nClasses         : 3 (Setosa, Versicolor, Virginica)\n`;
  txt += `Algorithm       : K-Nearest Neighbors (k=${bestK})\nTrain/Test Split: 80% / 20%\nScaling         : StandardScaler\n\n`;
  txt += `Test Accuracy   : ${(accuracy*100).toFixed(2)}%\n\nClassification Report:\n`;
  txt += `${'Class'.padEnd(14)}${'Precision'.padEnd(12)}${'Recall'.padEnd(12)}${'F1-Score'.padEnd(12)}Support\n`;
  txt += '-'.repeat(58)+'\n';
  report.forEach(r => {
    txt += `${r.name.padEnd(14)}${r.precision.toFixed(2).padEnd(12)}${r.recall.toFixed(2).padEnd(12)}${r.f1.toFixed(2).padEnd(12)}${r.support}\n`;
  });
  txt += `\nConfusion Matrix:\n${cm.map(row=>row.join('  ')).join('\n')}\n\n`;
  const newSamples = [[5.1,3.5,1.4,0.2],[6.7,3.0,5.2,2.3],[5.9,2.9,4.2,1.5]];
  txt += 'Predictions on New Samples:\n';
  newSamples.forEach((s,i) => {
    const r = predictFlower(model.trainScaled, model.trainLabels, model.scaler, s, bestK);
    txt += `  Sample ${i+1}: [${s.join(', ')}] → Predicted: ${r.prediction}\n`;
  });
  txt += `\n${line}\nEnd of Report\n`;

  res.setHeader('Content-Type', 'text/plain');
  res.setHeader('Content-Disposition', 'attachment; filename="model_summary_report.txt"');
  res.send(txt);
});

// ── Serve frontend static files ──────────────────────────────
app.use(express.static(path.join(__dirname, '..', 'frontend')));
app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, '..', 'frontend', 'index.html'));
});

app.listen(PORT, () => {
  console.log(`🌐  Server running at http://localhost:${PORT}`);
  console.log(`📊  Open http://localhost:${PORT} in your browser\n`);
});
