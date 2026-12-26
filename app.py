import gradio as gr
import joblib
import numpy as np

# Load saved model
saved_data = joblib.load("iris_model.joblib")

model = saved_data["model"]
target_names = saved_data["target_names"]

# Prediction function
def predict_flower(sepal_length, sepal_width,
                   petal_length, petal_width):

    values = [
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]

    # Check empty inputs
    if any(value is None for value in values):
        return "Error: Please enter all four measurements."

    try:
        values = [float(value) for value in values]
    except (ValueError, TypeError):
        return "Error: Please enter valid numbers."

    # Check invalid measurements
    if not np.all(np.isfinite(values)):
        return "Error: Measurements must be finite numbers."

    if any(value <= 0 or value > 10 for value in values):
        return "Error: Enter measurements greater than 0 and at most 10 cm."

    # Predict flower
    input_data = np.array(values).reshape(1, -1)

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    flower_name = target_names[prediction]
    confidence = probabilities[prediction] * 100

    return (
        f"Predicted Flower: {flower_name.title()}\n"
        f"Confidence: {confidence:.2f}%"
    )


# Create Gradio interface
with gr.Blocks(title="Iris Flower Prediction") as demo:

    gr.Markdown("# 🌸 Iris Flower Prediction")
    gr.Markdown(
        "Enter the four flower measurements in centimeters "
        "to predict the Iris flower species."
    )

    with gr.Row():
        sepal_length = gr.Number(
            label="Sepal Length (cm)", value=5.1
        )
        sepal_width = gr.Number(
            label="Sepal Width (cm)", value=3.5
        )

    with gr.Row():
        petal_length = gr.Number(
            label="Petal Length (cm)", value=1.4
        )
        petal_width = gr.Number(
            label="Petal Width (cm)", value=0.2
        )

    predict_button = gr.Button("Predict Flower", variant="primary")

    output = gr.Textbox(
        label="Prediction Result",
        lines=3
    )

    predict_button.click(
        fn=predict_flower,
        inputs=[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ],
        outputs=output
    )

    gr.Markdown(
        "Model: Random Forest Classifier | "
        "Dataset: Iris Flower Dataset"
    )

# Launch application
if __name__ == "__main__":
    demo.launch()