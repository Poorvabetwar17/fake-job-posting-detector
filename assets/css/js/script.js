
const API_URL = "http://127.0.0.1:8000/predict";

document.addEventListener("DOMContentLoaded", () => {

    const jobForm = document.getElementById("jobForm");
    const jobText = document.getElementById("jobText");
    const resultBox = document.getElementById("result");
    const submitButton = document.getElementById("analyzeButton");

    // Check that all required HTML elements exist
    if (!jobForm || !jobText || !resultBox || !submitButton) {
        console.error("Required HTML elements were not found.");
        return;
    }

    jobForm.addEventListener("submit", async (event) => {

        event.preventDefault();

        const text = jobText.value.trim();

        if (text.length < 10) {
            resultBox.textContent =
                "Please enter at least 10 characters.";
            return;
        }

        submitButton.disabled = true;
        submitButton.textContent = "Analyzing...";
        resultBox.textContent = "Analyzing job posting...";

        try {

            const response = await fetch(API_URL, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    job_text: text
                })
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.detail || "Prediction failed.");
            }

            const probability =
                (data.fraud_probability * 100).toFixed(2);

            resultBox.replaceChildren();

            const heading = document.createElement("h3");
            heading.textContent = data.result;

            const prediction = document.createElement("p");
            prediction.textContent =
                `Prediction: ${data.prediction}`;

            const score = document.createElement("p");
            score.textContent =
                `Fraud probability: ${probability}%`;

            const threshold = document.createElement("p");
            threshold.textContent =
                `Decision threshold: ${(data.threshold * 100).toFixed(0)}%`;

            const disclaimer = document.createElement("small");
            disclaimer.textContent = data.disclaimer;

            resultBox.append(
                heading,
                prediction,
                score,
                threshold,
                disclaimer
            );

        } catch (error) {

            console.error("API Error:", error);

            resultBox.textContent =
                "Unable to connect to the prediction API. " +
                "Please check that the backend is running.";

        } finally {

            submitButton.disabled = false;
            submitButton.textContent = "Analyze Job";

        }
    });

    console.log("Fake Job Detector frontend loaded successfully.");

});
