import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import average_precision_score

# --- GLOBAL CONFIGURATION (MUST MATCH PREPROCESSING) ---
FEATURE_NAME = "ResNET_TF2"
FEATURE_DIM = 2048
WINDOW_SIZE = 120 # Sequence Length
NUM_CLASSES = 13 # Number of event types

PROCESSED_DATA_DIR = "./soccernet_processed_samples"
MODEL_SAVE_DIR = "./soccernet_ensemble_models" # NEW: Directory to save final models
TARGET_SPLITS = ["train", "valid"]
# -----------------------------------------------------

# --- UTILITY FUNCTIONS ---

def load_processed_data(split):
    """Loads the preprocessed X and Y NumPy arrays for a given split."""
    X_filename = f'X_{split}_{FEATURE_NAME}_features.npy'
    Y_filename = f'Y_{split}_labels.npy'

    X_path = os.path.join(PROCESSED_DATA_DIR, X_filename)
    Y_path = os.path.join(PROCESSED_DATA_DIR, Y_filename)

    if not os.path.exists(X_path) or not os.path.exists(Y_path):
        print(f"Error: Missing data files for {split} split at {PROCESSED_DATA_DIR}")
        return None, None

    X = np.load(X_path)
    Y = np.load(Y_path)
    print(f"Loaded {split} data: X shape {X.shape}, Y shape {Y.shape}")
    return X, Y

def compile_model(model):
    """Compiles the model with standard settings for multi-label classification."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

# --- 1. MODEL DEFINITIONS (Identical to previous) ---

def build_bi_lstm_model(name="Bi-LSTM_Model"):
    inputs = keras.Input(shape=(WINDOW_SIZE, FEATURE_DIM))
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=False))(inputs)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(NUM_CLASSES, activation='sigmoid', name=f"{name}_output")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name=name)
    compile_model(model)
    return model

def build_tcn_model(name="TCN_Model"):
    inputs = keras.Input(shape=(WINDOW_SIZE, FEATURE_DIM))
    x = layers.Conv1D(filters=64, kernel_size=5, activation='relu', padding='causal')(inputs)
    x = layers.BatchNormalization()(x)
    for i in range(3):
        dilation_rate = 2 ** i
        x = layers.Conv1D(filters=64, kernel_size=5, activation='relu', padding='causal', dilation_rate=dilation_rate)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
    x = layers.GlobalMaxPool1D()(x) 
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(NUM_CLASSES, activation='sigmoid', name=f"{name}_output")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name=name)
    compile_model(model)
    return model

def build_transformer_model(name="Transformer_Model", head_size=128, num_heads=4, ff_dim=4):
    def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0.3):
        x = layers.LayerNormalization(epsilon=1e-6)(inputs)
        x = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(x, x)
        x = layers.Dropout(dropout)(x)
        res = x + inputs
        x = layers.LayerNormalization(epsilon=1e-6)(res)
        x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
        return x + res

    inputs = keras.Input(shape=(WINDOW_SIZE, FEATURE_DIM))
    x = inputs
    for _ in range(2):
        x = transformer_encoder(x, head_size, num_heads, ff_dim)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='sigmoid', name=f"{name}_output")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name=name)
    compile_model(model)
    return model

# --- 2. ENSEMBLE TRAINING & SAVING ---

def train_and_save_ensemble(models, X_train, Y_train, X_valid, Y_valid):
    """
    Trains each model, saves the best version (weights, then full model), 
    and returns the final saved paths for deployment.
    """
    
    saved_model_paths = []
    
    if not os.path.exists(MODEL_SAVE_DIR):
        os.makedirs(MODEL_SAVE_DIR)
    
    for model in models:
        model_name = model.name
        
        # 1. Define checkpoint path (for best weights during training)
        checkpoint_filepath = f'./model_checkpoints/{model_name}_best.weights.h5'
        os.makedirs(os.path.dirname(checkpoint_filepath), exist_ok=True)
        
        # 2. Define final save path (Keras format for deployment)
        final_save_path = os.path.join(MODEL_SAVE_DIR, f'{model_name}_saved_model.keras')
        
        print(f"\n--- Training {model_name} ---")

        model_checkpoint_callback = keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            monitor='val_loss',
            mode='min',
            save_best_only=True,
            verbose=0
        )
        early_stopping_callback = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True
        )

        model.fit(
            X_train, Y_train,
            validation_data=(X_valid, Y_valid),
            epochs=20, # Reduced epochs for demonstration/fast saving
            batch_size=32,
            callbacks=[model_checkpoint_callback, early_stopping_callback],
            verbose=1 
        )
        
        # 3. Load the best weights and save the ENTIRE model for deployment
        model.load_weights(checkpoint_filepath)
        model.save(final_save_path)
        saved_model_paths.append(final_save_path)
        print(f"✅ Model saved successfully to: {final_save_path}")
        
        # Simple evaluation printout 
        Y_pred_proba = model.predict(X_valid, verbose=0)
        map_score_individual = average_precision_score(Y_valid, Y_pred_proba, average='macro')
        print(f"    Validation MAP: {map_score_individual:.4f}")

    return saved_model_paths


# --- 3. PREDICTION WRAPPER (For Deployment) ---

# Mapping for event classes (Used for interpreting the multi-hot output)
EVENT_CLASSES = [
    "card", "substitution", "penalty", "kick-off", "goal",
    "shot on target", "shot off target", "foul", "corner",
    "throw-in", "offside", "clearance", "challenge"
]

def ensemble_prediction_wrapper(feature_chunk, model_paths):
    """
    Loads saved models, performs soft voting ensemble prediction on a single chunk.
    
    Args:
        feature_chunk (np.ndarray): A single chunk of video features (shape: 1, 120, 2048).
        model_paths (list): List of file paths for the saved models.
        
    Returns:
        dict: Predicted events and their confidence scores.
    """
    if feature_chunk.ndim == 2:
        # Reshape to (1, 120, 2048) if a single chunk is passed
        feature_chunk = np.expand_dims(feature_chunk, axis=0) 
    
    all_predictions = []
    
    print("\nStarting Ensemble Inference...")
    
    for path in model_paths:
        try:
            # Load the entire model
            model = keras.models.load_model(path, compile=False) 
            
            # Predict
            y_proba = model.predict(feature_chunk, verbose=0)[0] # [0] for single batch prediction
            all_predictions.append(y_proba)
            print(f" - Loaded and predicted with {os.path.basename(path)}")
        except Exception as e:
            print(f" - Error loading model from {path}: {e}")
            
    if not all_predictions:
        return {"Error": "No models could be loaded for inference."}
        
    # Soft Voting: Average the probabilities
    ensemble_prediction = np.mean(all_predictions, axis=0)
    
    # Process results for output
    results = {}
    for i, score in enumerate(ensemble_prediction):
        if score > 0.1: # Use a threshold for reporting confidence
            results[EVENT_CLASSES[i]] = float(f"{score:.4f}")
            
    return results

# =================================================================
# EXECUTION
# =================================================================

if __name__ == "__main__":
    # Ensure TensorFlow uses eager execution (optional, often good for debugging)
    tf.config.run_functions_eagerly(True)
    
    # 1. Load Data
    X_train, Y_train = load_processed_data("train")
    X_valid, Y_valid = load_processed_data("valid")
    
    if X_train is None or X_valid is None:
        exit()

    # 2. Initialize Models
    ensemble_models = [
        build_bi_lstm_model(),
        build_tcn_model(),
        build_transformer_model()
    ]

    # 3. Train all models and save the final versions
    # Renamed the function call to reflect its new purpose
    final_model_paths = train_and_save_ensemble(ensemble_models, X_train, Y_train, X_valid, Y_valid)
    
    print("\n===================================================")
    print("✅ TRAINING & SAVING COMPLETE.")
    print(f"Saved models are ready for deployment: {final_model_paths}")
    print("===================================================")
    
    # --- DEMO: Test the Prediction Wrapper (for next phase) ---
    print("\n--- DEMO: Testing the Prediction Wrapper on a Sample ---")
    
    # Use the first valid chunk as a sample input
    sample_chunk = X_valid[0]
    
    # Get predictions using the new deployment function
    predictions = ensemble_prediction_wrapper(sample_chunk, final_model_paths)
    
    # True labels for comparison
    true_labels = [EVENT_CLASSES[i] for i, label in enumerate(Y_valid[0]) if label == 1.0]

    print(f"\n--- INFERENCE RESULTS FOR SAMPLE CHUNK ---")
    print(f"True Events (Ground Truth): {true_labels if true_labels else 'None'}")
    print(f"Predicted Events (Score > 0.1):")
    if predictions:
        for event, score in predictions.items():
            print(f"  > {event}: {score:.4f}")
    else:
        print("No events predicted above threshold.")
