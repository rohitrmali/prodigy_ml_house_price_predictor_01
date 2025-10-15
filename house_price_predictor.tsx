import React, { useState, useEffect } from 'react';
import { LineChart, Line, ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { Home, TrendingUp } from 'lucide-react';

const HousePricePredictor = () => {
  const [model, setModel] = useState(null);
  const [predictions, setPredictions] = useState([]);
  const [sqft, setSqft] = useState(2000);
  const [bedrooms, setBedrooms] = useState(3);
  const [bathrooms, setBathrooms] = useState(2);
  const [predictedPrice, setPredictedPrice] = useState(null);

  // Generate synthetic training data
  const generateData = (n = 100) => {
    const data = [];
    for (let i = 0; i < n; i++) {
      const sqft = 800 + Math.random() * 3200;
      const beds = Math.floor(1 + Math.random() * 5);
      const baths = Math.floor(1 + Math.random() * 4);
      
      // True relationship with some noise
      const price = 50000 + (sqft * 150) + (beds * 20000) + (baths * 15000) + (Math.random() - 0.5) * 50000;
      
      data.push({ sqft, beds, baths, price });
    }
    return data;
  };

  // Multiple Linear Regression using Normal Equation
  const trainModel = (data) => {
    const n = data.length;
    
    // Create design matrix X and target vector y
    const X = data.map(d => [1, d.sqft, d.beds, d.baths]);
    const y = data.map(d => d.price);
    
    // Calculate (X^T * X)
    const XtX = multiplyMatrices(transpose(X), X);
    
    // Calculate (X^T * y)
    const Xty = multiplyMatrixVector(transpose(X), y);
    
    // Solve for coefficients using Gaussian elimination
    const coefficients = solveLinearSystem(XtX, Xty);
    
    // Calculate R² score
    const predictions = X.map(row => 
      row.reduce((sum, val, idx) => sum + val * coefficients[idx], 0)
    );
    
    const yMean = y.reduce((a, b) => a + b) / n;
    const ssTot = y.reduce((sum, val) => sum + Math.pow(val - yMean, 2), 0);
    const ssRes = y.reduce((sum, val, idx) => sum + Math.pow(val - predictions[idx], 2), 0);
    const r2 = 1 - (ssRes / ssTot);
    
    return {
      intercept: coefficients[0],
      sqftCoef: coefficients[1],
      bedsCoef: coefficients[2],
      bathsCoef: coefficients[3],
      r2: r2
    };
  };

  // Matrix multiplication helper
  const multiplyMatrices = (A, B) => {
    const result = Array(A.length).fill(0).map(() => Array(B[0].length).fill(0));
    for (let i = 0; i < A.length; i++) {
      for (let j = 0; j < B[0].length; j++) {
        for (let k = 0; k < B.length; k++) {
          result[i][j] += A[i][k] * B[k][j];
        }
      }
    }
    return result;
  };

  // Matrix-vector multiplication
  const multiplyMatrixVector = (A, v) => {
    return A.map(row => row.reduce((sum, val, idx) => sum + val * v[idx], 0));
  };

  // Transpose matrix
  const transpose = (matrix) => {
    return matrix[0].map((_, colIndex) => matrix.map(row => row[colIndex]));
  };

  // Solve linear system using Gaussian elimination
  const solveLinearSystem = (A, b) => {
    const n = A.length;
    const augmented = A.map((row, i) => [...row, b[i]]);
    
    // Forward elimination
    for (let i = 0; i < n; i++) {
      let maxRow = i;
      for (let k = i + 1; k < n; k++) {
        if (Math.abs(augmented[k][i]) > Math.abs(augmented[maxRow][i])) {
          maxRow = k;
        }
      }
      [augmented[i], augmented[maxRow]] = [augmented[maxRow], augmented[i]];
      
      for (let k = i + 1; k < n; k++) {
        const factor = augmented[k][i] / augmented[i][i];
        for (let j = i; j <= n; j++) {
          augmented[k][j] -= factor * augmented[i][j];
        }
      }
    }
    
    // Back substitution
    const x = Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
      x[i] = augmented[i][n];
      for (let j = i + 1; j < n; j++) {
        x[i] -= augmented[i][j] * x[j];
      }
      x[i] /= augmented[i][i];
    }
    
    return x;
  };

  // Predict price
  const predict = (model, sqft, beds, baths) => {
    return model.intercept + 
           (model.sqftCoef * sqft) + 
           (model.bedsCoef * beds) + 
           (model.bathsCoef * baths);
  };

  // Initialize model on mount
  useEffect(() => {
    const trainingData = generateData(100);
    const trainedModel = trainModel(trainingData);
    setModel(trainedModel);
    
    // Generate predictions for visualization
    const predData = trainingData.map(d => ({
      actual: d.price,
      predicted: predict(trainedModel, d.sqft, d.beds, d.baths),
      sqft: d.sqft
    })).sort((a, b) => a.sqft - b.sqft);
    
    setPredictions(predData);
  }, []);

  // Update prediction when inputs change
  useEffect(() => {
    if (model) {
      const price = predict(model, sqft, bedrooms, bathrooms);
      setPredictedPrice(price);
    }
  }, [sqft, bedrooms, bathrooms, model]);

  if (!model) return <div className="flex items-center justify-center h-screen">Loading...</div>;

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-8">
      <div className="max-w-6xl mx-auto">
        <div className="bg-white rounded-lg shadow-xl p-8 mb-8">
          <div className="flex items-center gap-3 mb-6">
            <Home className="w-8 h-8 text-indigo-600" />
            <h1 className="text-3xl font-bold text-gray-800">House Price Prediction Model</h1>
          </div>
          
          <div className="grid md:grid-cols-2 gap-8">
            {/* Input Section */}
            <div className="space-y-6">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  Square Footage: {sqft.toLocaleString()} sq ft
                </label>
                <input
                  type="range"
                  min="800"
                  max="4000"
                  value={sqft}
                  onChange={(e) => setSqft(Number(e.target.value))}
                  className="w-full h-2 bg-indigo-200 rounded-lg appearance-none cursor-pointer"
                />
              </div>
              
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  Bedrooms: {bedrooms}
                </label>
                <input
                  type="range"
                  min="1"
                  max="6"
                  value={bedrooms}
                  onChange={(e) => setBedrooms(Number(e.target.value))}
                  className="w-full h-2 bg-indigo-200 rounded-lg appearance-none cursor-pointer"
                />
              </div>
              
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  Bathrooms: {bathrooms}
                </label>
                <input
                  type="range"
                  min="1"
                  max="5"
                  value={bathrooms}
                  onChange={(e) => setBathrooms(Number(e.target.value))}
                  className="w-full h-2 bg-indigo-200 rounded-lg appearance-none cursor-pointer"
                />
              </div>
              
              <div className="bg-indigo-50 rounded-lg p-6 border-2 border-indigo-200">
                <div className="flex items-center gap-2 mb-2">
                  <TrendingUp className="w-5 h-5 text-indigo-600" />
                  <h3 className="text-lg font-semibold text-gray-800">Predicted Price</h3>
                </div>
                <p className="text-4xl font-bold text-indigo-600">
                  ${predictedPrice?.toLocaleString(undefined, {maximumFractionDigits: 0})}
                </p>
              </div>
              
              <div className="bg-gray-50 rounded-lg p-4 space-y-2 text-sm">
                <h3 className="font-semibold text-gray-700 mb-3">Model Coefficients</h3>
                <p className="text-gray-600">Intercept: ${model.intercept.toLocaleString(undefined, {maximumFractionDigits: 0})}</p>
                <p className="text-gray-600">Square Footage: ${model.sqftCoef.toFixed(2)}/sq ft</p>
                <p className="text-gray-600">Bedrooms: ${model.bedsCoef.toLocaleString(undefined, {maximumFractionDigits: 0})}</p>
                <p className="text-gray-600">Bathrooms: ${model.bathsCoef.toLocaleString(undefined, {maximumFractionDigits: 0})}</p>
                <p className="text-gray-600 font-semibold mt-3">R² Score: {model.r2.toFixed(4)}</p>
              </div>
            </div>
            
            {/* Visualization Section */}
            <div className="space-y-6">
              <div>
                <h3 className="text-lg font-semibold text-gray-700 mb-4">Model Performance</h3>
                <ResponsiveContainer width="100%" height={250}>
                  <ScatterChart>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis 
                      dataKey="actual" 
                      name="Actual Price" 
                      label={{ value: 'Actual Price ($)', position: 'bottom' }}
                      tickFormatter={(val) => `${(val/1000).toFixed(0)}k`}
                    />
                    <YAxis 
                      dataKey="predicted" 
                      name="Predicted Price"
                      label={{ value: 'Predicted Price ($)', angle: -90, position: 'left' }}
                      tickFormatter={(val) => `${(val/1000).toFixed(0)}k`}
                    />
                    <Tooltip 
                      formatter={(val) => `$${val.toLocaleString(undefined, {maximumFractionDigits: 0})}`}
                    />
                    <Scatter data={predictions} fill="#4f46e5" />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
              
              <div>
                <h3 className="text-lg font-semibold text-gray-700 mb-4">Price vs Square Footage</h3>
                <ResponsiveContainer width="100%" height={250}>
                  <LineChart data={predictions}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis 
                      dataKey="sqft" 
                      label={{ value: 'Square Footage', position: 'bottom' }}
                      tickFormatter={(val) => `${(val/1000).toFixed(1)}k`}
                    />
                    <YAxis 
                      label={{ value: 'Price ($)', angle: -90, position: 'left' }}
                      tickFormatter={(val) => `${(val/1000).toFixed(0)}k`}
                    />
                    <Tooltip 
                      formatter={(val) => `$${val.toLocaleString(undefined, {maximumFractionDigits: 0})}`}
                    />
                    <Legend />
                    <Line type="monotone" dataKey="actual" stroke="#94a3b8" strokeWidth={2} dot={false} name="Actual" />
                    <Line type="monotone" dataKey="predicted" stroke="#4f46e5" strokeWidth={2} dot={false} name="Predicted" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
        
        <div className="bg-white rounded-lg shadow-lg p-6">
          <h3 className="text-lg font-semibold text-gray-800 mb-3">About This Model</h3>
          <p className="text-gray-600 leading-relaxed">
            This linear regression model predicts house prices using three features: square footage, number of bedrooms, 
            and number of bathrooms. The model was trained on synthetic data using the Normal Equation method, which 
            finds the optimal coefficients by solving the equation (X<sup>T</sup>X)θ = X<sup>T</sup>y. The R² score 
            indicates how well the model fits the training data, with values closer to 1 indicating better fit.
          </p>
        </div>
      </div>
    </div>
  );
};

export default HousePricePredictor;