import os
import numpy as np
import json
import pickle
import time
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from SoccerNet.Downloader import SoccerNetDownloader, getListGames

# =================================================================
# GLOBAL CONFIGURATION VARIABLES
# =================================================================
FEATURE_NAME = "ResNET_TF2" # Must match downloaded features (e.g., ResNET_TF2, ResNET_PCA512)
FEATURE_DIM = 2048         # Dimension of ResNET_TF2 features
TARGET_SPLITS = ["train", "valid"] 
WINDOW_SIZE = 120          # Frames per chunk (e.g., 60 seconds at 2 FPS)
FPS = 2                    # Frames per second that features were extracted at
MAX_RETRIES = 5            # For robust downloading

LOCAL_DATA_DIR = "./soccernet_data"
PROCESSED_DATA_DIR = "./soccernet_processed_samples" # Output directory for final arrays
GOOGLE_DRIVE_FOLDER_NAME = "SoccerNet_Preprocessed_Data_For_Model" 
CREDENTIALS_FILE = 'credentials.json'
SCOPES = ['https://www.googleapis.com/auth/drive'] 

# Mapping for event classes (SoccerNet-v2 labels)
EVENT_CLASSES = [
    "card", "substitution", "penalty", "kick-off", "goal",
    "shot on target", "shot off target", "foul", "corner",
    "throw-in", "offside", "clearance", "challenge"
]
NUM_CLASSES = len(EVENT_CLASSES)

# =================================================================
# GOOGLE DRIVE / AUTHENTICATION FUNCTIONS
# =================================================================

def authenticate_google_drive():
    """Authenticates with Google Drive and returns the Drive service object."""
    creds = None
    if os.path.exists('token.pickle'):
        with open('token.pickle', 'rb') as token:
            creds = pickle.load(token)
    
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.pickle', 'wb') as token:
            pickle.dump(creds, token)
    return build('drive', 'v3', credentials=creds)

def get_or_create_folder(service, folder_name):
    """Checks if a folder exists and creates it if it doesn't, returning its ID."""
    query = f"name='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    response = service.files().list(q=query, spaces='drive', fields='files(id)').execute()
    
    files = response.get('files', [])
    if files:
        return files[0]['id']
    else:
        file_metadata = {'name': folder_name, 'mimeType': 'application/vnd.google-apps.folder'}
        file = service.files().create(body=file_metadata, fields='id').execute()
        return file.get('id')

def upload_file_to_drive(drive_service, local_file_path, drive_folder_id):
    """Uploads a single file to the specified Google Drive folder."""
    filename = os.path.basename(local_file_path)
    file_metadata = {
        'name': filename,
        'parents': [drive_folder_id]
    }
    
    try:
        media = MediaFileUpload(local_file_path, resumable=True)
        drive_service.files().create(
            body=file_metadata,
            media_body=media,
            fields='id'
        ).execute()
        print(f"    Uploaded: {filename}")
        return True
    except Exception as e:
        print(f"    ERROR uploading {filename}: {e}")
        return False

# =================================================================
# 1. DOWNLOAD LOGIC (Robust, with retry mechanism)
# =================================================================

def download_soccernet_data(downloader):
    """Downloads required files with retries."""
    
    # Files needed: Features for halves 1 & 2, and the ground-truth labels
    download_files = [f"1_{FEATURE_NAME}.npy", f"2_{FEATURE_NAME}.npy", "Labels-v2.json"]
    
    # Check if the download was successful previously
    example_game_list = getListGames(split=TARGET_SPLITS[0])
    if example_game_list:
        # Check if the feature file for the first game in the split exists
        example_game_path = os.path.join(LOCAL_DATA_DIR, example_game_list[0], '1', f'1_{FEATURE_NAME}.npy')
        if os.path.exists(example_game_path):
            print(f"\nFeature files detected locally. Skipping download.")
            return

    for attempt in range(MAX_RETRIES):
        try:
            print(f"\nStarting download attempt {attempt + 1}/{MAX_RETRIES} for {TARGET_SPLITS} split...")
            downloader.downloadGames(
                files=download_files,
                split=TARGET_SPLITS
            )
            print("Download successful.")
            return
            
        except Exception as e:
            print(f"Download failed: {e}")
            if attempt < MAX_RETRIES - 1:
                print("Retrying in 60 seconds...")
                time.sleep(60)
            else:
                print("Maximum download retries reached. Stopping.")
                raise

# =================================================================
# 2. PREPROCESSING LOGIC (Core of the AI step)
# =================================================================

def create_training_samples(game_path_fragment):
    """
    Loads features and JSON labels, and generates feature chunks with multi-hot labels.
    game_path_fragment includes league/season/game_name.
    """
    game_dir = os.path.join(LOCAL_DATA_DIR, game_path_fragment)
    game_name = os.path.basename(game_dir)
    
    # 1. Load Features
    feat_half1_path = os.path.join(game_dir,f'1_{FEATURE_NAME}.npy')
    feat_half2_path = os.path.join(game_dir,f'2_{FEATURE_NAME}.npy')
    
    if not os.path.exists(feat_half1_path) or not os.path.exists(feat_half2_path):
        return []

    try:
        features_half1 = np.load(feat_half1_path)
        features_half2 = np.load(feat_half2_path)
    except Exception as e:
        print(f"  --> ERROR loading features for {game_name}: {e}")
        return []
        
    if features_half1.shape[1] != FEATURE_DIM or features_half2.shape[1] != FEATURE_DIM:
        raise ValueError(f"Feature dimension mismatch for {game_name}.")

    # 2. Load and Process Labels (Direct JSON loading to fix ImportErrors)
    labels_path = os.path.join(game_dir, 'Labels-v2.json')
    try:
        with open(labels_path, 'r') as f:
            raw_labels = json.load(f)
    except Exception:
        return []
    
    events_per_second = {}
    for event_data in raw_labels.get("annotations", []):
        time_str = event_data.get("timestamp")
        event_label = event_data.get("label")
        
        try:
            h, m, s_ms = time_str.split(':')
            s = int(s_ms.split(',')[0]) 
            total_seconds = int(h) * 3600 + int(m) * 60 + int(s)
            sec_index = int(total_seconds)
            
            if event_label not in EVENT_CLASSES: continue

            if sec_index not in events_per_second:
                events_per_second[sec_index] = []
            events_per_second[sec_index].append(event_label)
        except Exception:
            continue

    # 3. Generate Training Samples (Chunking Logic)
    all_samples = []
    
    for half_idx, features in enumerate([features_half1, features_half2], start=1):
        num_frames = features.shape[0]
        
        # Sliding window with 50% overlap (WINDOW_SIZE // 2 step)
        for start_frame in range(0, num_frames - WINDOW_SIZE + 1, WINDOW_SIZE // 2): 
            end_frame = start_frame + WINDOW_SIZE
            if end_frame > num_frames: continue 

            feature_chunk = features[start_frame:end_frame]
            label_vector = np.zeros(NUM_CLASSES, dtype=np.float32)

            start_time_sec = start_frame / FPS
            end_time_sec = end_frame / FPS
            
            # Create multi-hot label vector for the chunk
            for t, event_names in events_per_second.items():
                if start_time_sec <= t < end_time_sec:
                    for name in event_names:
                        try:
                            class_index = EVENT_CLASSES.index(name)
                            label_vector[class_index] = 1.0 
                        except ValueError:
                            pass 

            all_samples.append({
                'game': game_path_fragment, # Store the full path fragment for later filtering
                'half': half_idx,
                'feature': feature_chunk,
                'label': label_vector
            })
    return all_samples

def preprocess_soccernet_data():
    """Iterates through all games and collects training samples."""
    print("\nStarting data preprocessing (Chunking features and labeling samples)...")
    all_dataset_samples = []
    
    for split in TARGET_SPLITS:
        game_names = getListGames(split=split)
        
        for game_path_fragment in game_names:
            # We use game_path_fragment directly since getListGames returns the full path (e.g., 'league/season/game')
            
            # Check if the game directory exists at the expected local path
            game_dir_check = os.path.join(LOCAL_DATA_DIR, game_path_fragment)
            
            if os.path.isdir(game_dir_check):
                print(f"  -> Processing {game_path_fragment}")
                samples = create_training_samples(game_path_fragment)
                all_dataset_samples.extend(samples)
            else:
                # This warns the user if the expected directory structure is missing
                print(f"  -> WARNING: Directory not found locally for: {game_path_fragment}. Skipping.")


    return all_dataset_samples

# =================================================================
# 3. SAVE AND UPLOAD EXECUTION
# =================================================================

def save_and_upload_samples(dataset_samples, drive_service, drive_folder_id):
    """Saves processed samples locally and uploads them to Google Drive."""
    print("\nStarting local save and cloud upload...")
    if not os.path.exists(PROCESSED_DATA_DIR):
        os.makedirs(PROCESSED_DATA_DIR)

    # Save samples grouped by split
    for split in TARGET_SPLITS:
        # Filter samples based on the league/season structure found in game_path_fragment
        
        # We need a robust way to match the split name to the path fragment
        # SoccerNet returns paths like 'england_epl/2015-2016/...'
        # We check if the path fragment contains the split name (e.g., 'train')
        split_samples = [s for s in dataset_samples if split in s['game'].lower()] 
        
        if not split_samples:
            print(f"No samples found for split: {split}. Skipping upload.")
            continue

        print(f"\nProcessing {split} split ({len(split_samples)} samples)...")
        
        # Stack features (X) and labels (Y) into single NumPy arrays
        X = np.array([s['feature'] for s in split_samples])
        Y = np.array([s['label'] for s in split_samples])
        
        # Define local file paths
        x_filename = f'X_{split}_{FEATURE_NAME}_features.npy'
        y_filename = f'Y_{split}_labels.npy'
        x_local_path = os.path.join(PROCESSED_DATA_DIR, x_filename)
        y_local_path = os.path.join(PROCESSED_DATA_DIR, y_filename)

        # Save locally
        np.save(x_local_path, X)
        np.save(y_local_path, Y)
        print(f"  Saved locally: {x_filename} (Shape: {X.shape}) and {y_filename} (Shape: {Y.shape})")
        
        # Upload to Google Drive
        upload_file_to_drive(drive_service, x_local_path, drive_folder_id)
        upload_file_to_drive(drive_service, y_local_path, drive_folder_id)
        


if __name__ == "__main__":
    # Ensure local dir exists
    if not os.path.exists(LOCAL_DATA_DIR):
        os.makedirs(LOCAL_DATA_DIR)

    # --- Step 1: Download Data (Features and Labels) ---
    downloader = SoccerNetDownloader(LocalDirectory=LOCAL_DATA_DIR)
    
    # NOTE: The download must be successful for preprocessing to work.
    try:
        download_soccernet_data(downloader)
    except Exception:
        print("\n❌ Critical Download Error. Cannot proceed with preprocessing.")
        exit()
        
    # --- Step 2: Preprocess Data ---
    final_dataset_samples = preprocess_soccernet_data()

    if not final_dataset_samples:
        print("\n❌ Cannot upload: No samples were prepared. Verify feature files exist locally.")
    else:
        # --- Step 3: Authenticate and Upload ---
        try:
            print("\nAuthenticating with Google Drive...")
            drive_service = authenticate_google_drive()
            destination_folder_id = get_or_create_folder(drive_service, GOOGLE_DRIVE_FOLDER_NAME)
            
            save_and_upload_samples(final_dataset_samples, drive_service, destination_folder_id)
            
            print("\n✅ **Pipeline Complete:** Preprocessed data is ready for model training.")
        except Exception as e:
            print(f"\n❌ **Google Drive Error:** Failed to authenticate or upload. Error: {e}")
