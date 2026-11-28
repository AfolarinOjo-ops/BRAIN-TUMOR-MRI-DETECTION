import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np

# 1. Load your saved model safely
model = load_model('my_model.h5')

# 2. Point to your balanced test directory
TEST_DIR_FINAL = "C:\\Users\\1040G7\\Documents\\INTERNSHIP\\NITDA\\Data_Science_Advance\\Brain_tumor_project\\Braintumour\\test"

test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    TEST_DIR_FINAL,
    target_size=(224, 224),
    batch_size=64,
    class_mode='categorical',
    shuffle=False
)

# 3. Generate predictions on the test set
predictions = model.predict(test_generator)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_generator.classes
class_labels = list(test_generator.class_indices.keys())

# 4. Save a chart showing the validation distribution results
plt.figure(figsize=(10, 5))
unique, counts = np.unique(predicted_classes, return_counts=True)
plt.bar([class_labels[i] for i in unique], counts, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
plt.title('Distribution of Model Predictions across Test Dataset')
plt.ylabel('Number of Classified Scans')
plt.xlabel('Predicted Pathology Class')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('test_predictions_distribution.png', dpi=300)
print("New data presentation chart generated and saved successfully!")