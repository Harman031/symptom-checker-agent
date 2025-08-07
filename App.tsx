import React, { useState } from 'react';
import axios from 'axios';

function App() {
  const [symptom, setSymptom] = useState('');
  const [result, setResult] = useState('');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const response = await axios.post('http://127.0.0.1:8000/predict', {
        symptom: symptom,
      });
      setResult(response.data.result);
    } catch (error) {
      setResult('Error: Could not fetch result');
    }
  };

  return (
    <div className="App">
      <h1>Symptom Checker</h1>
      <form onSubmit={handleSubmit}>
        <input
          type="text"
          value={symptom}
          onChange={(e) => setSymptom(e.target.value)}
          placeholder="Enter your symptom"
        />
        <button type="submit">Check</button>
      </form>
      <p>Result: {result}</p>
    </div>
  );
}

export default App;