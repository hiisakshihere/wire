document.getElementById('nextBtn').addEventListener('click', () => {
  const device = document.getElementById('deviceName').value.trim();
  const usage = document.getElementById('usageTime').value.trim();
  const problem = document.getElementById('problemDuration').value.trim();

  if (!device || !usage || !problem) {
    alert("Please fill in all fields before proceeding!");
    return;
  }

  document.getElementById('quiz-section').style.display = 'none';
  document.getElementById('upload-section').style.display = 'block';
});

document.getElementById('analyzeBtn').addEventListener('click', async () => {
  const fileInput = document.getElementById('imageUpload');
  const file = fileInput.files[0];
  if (!file) {
    alert("Please upload an image!");
    return;
  }

  const formData = new FormData();
  formData.append('file', file);

  try {
    const response = await fetch('/predict', { method: 'POST', body: formData });
    const result = await response.json();

    if (result.error) {
      alert("Error: " + result.error);
      return;
    }

    document.getElementById('upload-section').style.display = 'none';
    document.getElementById('result-section').style.display = 'block';

    document.getElementById('resultDevice').textContent = document.getElementById('deviceName').value;
    document.getElementById('prediction').textContent = result.prediction;
    document.getElementById('confidence').textContent = result.confidence;
    document.getElementById('action').textContent = result.action;

  } catch (error) {
    alert("An error occurred: " + error);
  }
});
