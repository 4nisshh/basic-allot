# TODO List for Adding Frontend to MNIST Digit Recognition Project

- [x] Edit mlasdf.py to save the trained model after training (torch.save(model.state_dict(), 'model.pth'))
- [x] Create app.py: Flask app that loads the saved model, serves the frontend, and handles image upload via POST for prediction
- [x] Create templates/index.html: HTML page with image upload form and result display
- [x] Create static/styles.css: Basic CSS styling for the frontend
- [x] Create static/script.js: Client-side JavaScript for handling form submission and displaying prediction result
- [x] Install Flask dependency if not present (pip install flask)
- [x] Run the Flask app (python app.py) and test by uploading an image like digit.jpg to verify prediction

# TODO List for Fixing Model Training and Prediction Bias

- [x] Update mlasdf.py to use Adam optimizer, set epochs to 50, add learning rate scheduler
- [x] Retrain the model with the updated training code
- [x] Save the updated model to model.pth
- [x] Test the prediction on digit.jpg to verify it works for various digits
