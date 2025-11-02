import os
import numpy as np
import cv2
import librosa
from moviepy.editor import VideoFileClip
from tqdm import tqdm
from scipy.signal import convolve1d

# --- Configuration Constants ---
# The duration of each video segment (or "chunk") in seconds.
# The AI will predict a highlight score for each segment.
SEGMENT_DURATION = 2.0  # 2.0 seconds per segment is a good starting point

def extract_audio_features(video_path, segment_duration):
    """
    Extracts the Short-Time Energy (STE) feature from the video's audio track.
    STE is a simple proxy for 'excitement' (e.g., loud cheers, explosive sounds).
    
    :param video_path: Path to the input video file.
    :param segment_duration: The length of each segment to calculate the STE for.
    :return: A list of STE values, one per video segment.
    """
    temp_audio_path = "temp_audio.wav"
    
    try:
        print("A1: Extracting audio track...")
        # 1. Extract audio using MoviePy
        clip = VideoFileClip(video_path)
        clip.audio.write_audiofile(temp_audio_path, logger=None, verbose=False)

        # 2. Load the audio file using librosa
        y, sr = librosa.load(temp_audio_path, sr=None)
        
        # 3. Calculate segment length in samples
        samples_per_segment = int(sr * segment_duration)
        num_segments = len(y) // samples_per_segment
        
        ste_values = []
        print(f"A2: Calculating Short-Time Energy (STE) for {num_segments} segments...")
        
        # 4. Calculate STE for each segment
        for i in range(num_segments):
            start_sample = i * samples_per_segment
            end_sample = start_sample + samples_per_segment
            segment = y[start_sample:end_sample]
            
            # STE is the sum of the square of the amplitude
            ste = np.sum(segment**2)
            ste_values.append(ste)
            
        print("✅ Audio feature extraction complete.")
        return ste_values

    except Exception as e:
        print(f"❌ Error during audio feature extraction: {e}")
        return []
    finally:
        # Clean up temporary audio file
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)


def extract_visual_features(video_path, segment_duration):
    """
    Extracts the frame difference feature to detect motion and scene cuts.
    
    :param video_path: Path to the input video file.
    :param segment_duration: The length of each segment (used for averaging).
    :return: A list of average frame difference values, one per video segment.
    """
    print("V1: Extracting visual features (Frame Differences)...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error opening video file: {video_path}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_per_segment = int(fps * segment_duration)
    
    frame_diffs = []
    prev_frame = None

    # Loop through all frames
    for _ in tqdm(range(total_frames), desc="V2: Processing frames"):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert frame to grayscale for simpler and faster difference calculation
        current_frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_frame is not None:
            # Calculate absolute difference between current and previous frame
            diff = cv2.absdiff(current_frame_gray, prev_frame)
            # Calculate the mean difference across all pixels
            mean_diff = np.mean(diff)
            frame_diffs.append(mean_diff)
        
        prev_frame = current_frame_gray

    cap.release()

    # 3. Aggregate frame differences into segment averages
    num_segments = len(frame_diffs) // frames_per_segment
    avg_diff_per_segment = []
    
    # We only care about the diffs, so we take the average difference 
    # value for all frames within each segment.
    for i in range(num_segments):
        start_index = i * frames_per_segment
        end_index = start_index + frames_per_segment
        segment_diffs = frame_diffs[start_index:end_index]
        if segment_diffs:
            avg_diff_per_segment.append(np.mean(segment_diffs))
        else:
            avg_diff_per_segment.append(0.0)

    print("✅ Visual feature extraction complete.")
    return avg_diff_per_segment


def process_video_for_features(video_path):
    """
    Main function to orchestrate the feature extraction process and combine results.
    """
    # 1. Extract Audio Features (STE)
    ste_features = extract_audio_features(video_path, SEGMENT_DURATION)
    
    # 2. Extract Visual Features (Motion/Cut Detection)
    motion_features = extract_visual_features(video_path, SEGMENT_DURATION)
    
    # Ensure both feature lists have the same length (truncate to the shortest one)
    min_length = min(len(ste_features), len(motion_features))
    
    ste_features = ste_features[:min_length]
    motion_features = motion_features[:min_length]

    # --- Placeholder for Text/Transcript Features (T) ---
    # To include text/transcript features, you would:
    # 1. Transcribe the audio (e.g., using Whisper).
    # 2. Apply NLP/Sentiment Analysis (e.g., NLTK/spaCy) to get a score per segment.
    # 3. Append this feature vector (T) to the combined array below.
    # The complexity of these libraries makes it best to add once the A/V foundation is solid.
    
    # 3. Combine features into a single array (Feature Matrix)
    # The final feature matrix shape will be (Number of Segments, Number of Features)
    feature_matrix = np.column_stack((ste_features, motion_features))
    
    print("\n--- Feature Extraction Summary ---")
    print(f"Video Segments (Chunks): {min_length}")
    print(f"Features per Segment: {feature_matrix.shape[1]} (STE, Motion)")
    print(f"Feature Matrix Shape: {feature_matrix.shape}")
    print("Feature Matrix (First 5 Segments):")
    print(feature_matrix[:5])
    
    return feature_matrix

# --- Execution Example ---
if __name__ == "__main__":
    # IMPORTANT: Replace this with the path to your actual video file.
    # We use the 'test_video.mp4' name from the previous discussion.
    TEST_VIDEO_PATH = "" 

    if not os.path.exists(TEST_VIDEO_PATH):
        print("="*60)
        print(f"ERROR: Video file '{TEST_VIDEO_PATH}' not found.")
        print("Please download a video and place it in the same directory.")
        print("For example, rename the BigBuckBunny clip to 'test_video.mp4'.")
        print("="*60)
    else:
        feature_data = process_video_for_features(TEST_VIDEO_PATH)
        # You would save this feature_data array to a file (e.g., .npy or .csv)
        # and use it as input for training your AI model, along with the 
        # corresponding ground truth labels (e.g., from SoccerNet or SumMe).

def detect_audio_excitement(audio_path, segment_duration=2.0, threshold_multiplier=1.8):
    """
    Detects spikes in audio energy (loudness/excitement) using RMS over segments.

    Args:
        audio_path (str): Path to the audio file.
        segment_duration (float): Duration of each segment in seconds.
        threshold_multiplier (float): Multiplier for the average RMS to set the excitement threshold.

    Returns:
        list: A list of start times (in seconds) of the exciting segments.
    """
    try:
        y, sr = librosa.load(audio_path, sr=None)
        samples_per_segment = int(sr * segment_duration)
        
        # Calculate RMS for non-overlapping segments
        rms_values = librosa.feature.rms(y=y, 
                                        frame_length=samples_per_segment, 
                                        hop_length=samples_per_segment)[0]
        
        # Set threshold based on the average RMS of the entire track
        mean_rms = np.mean(rms_values)
        excitement_threshold = mean_rms * threshold_multiplier
        
        exciting_moments_starts = []
        for i, rms in enumerate(rms_values):
            if rms > excitement_threshold:
                start_time = i * segment_duration
                exciting_moments_starts.append(start_time)
                
        return exciting_moments_starts, excitement_threshold
    
    except Exception as e:
        print(f"Audio Excitement Error: {e}")
        return [], 0.0

# --- Example of usage for Audio Excitement (requires a valid path) ---
# audio_file = 'path/to/your/audio.mp3'
# excitement_times, threshold = detect_audio_excitement(audio_file)
# print(f"Audio Excitement Times: {excitement_times}")


def detect_visual_salience(video_path, threshold=20.0):
    """
    Detects rapid scene changes or high motion by calculating the difference
    between consecutive frames.

    Args:
        video_path (str): Path to the video file.
        threshold (float): Difference threshold to classify a frame change as salient.

    Returns:
        list: A list of frame indices where a salient visual change was detected.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Visual Salience Error: Could not open video {video_path}")
        return []

    # Read the first frame
    ret, prev_frame = cap.read()
    if not ret:
        return []
    
    # Convert to grayscale for faster processing
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    salient_frame_indices = []
    frame_index = 1

    while True:
        ret, current_frame = cap.read()
        if not ret:
            break

        # Convert current frame to grayscale
        current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate the absolute difference between the two frames
        # The result is an image where bright pixels indicate change
        diff_frame = cv2.absdiff(current_gray, prev_gray)
        
        # Calculate the mean absolute difference (MAD) across all pixels
        mad_value = np.mean(diff_frame)

        if mad_value > threshold:
            salient_frame_indices.append(frame_index)
        
        # Update the previous frame for the next iteration
        prev_gray = current_gray
        frame_index += 1

    cap.release()
    
    # Get the frame rate to convert indices to time
    fps = cap.get(cv2.CAP_PROP_FPS) 
    if fps > 0:
        salient_times = [i / fps for i in salient_frame_indices]
        return salient_times
    else:
        # Fallback to just returning frame indices if FPS is 0 or unavailable
        return salient_frame_indices
    
# --- Example of usage for Visual Salience (requires a valid path) ---
# video_file = 'path/to/your/video.mp4'
# salient_moments = detect_visual_salience(video_file)
# print(f"Visual Salience Times/Indices: {salient_moments}")

# NOTE: This section requires additional installation:
# pip install transformers accelerate nltk
# Then, download VADER lexicon once:
# import nltk; nltk.download('vader_lexicon')

from transformers import pipeline
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Initialize ASR and Sentiment Analyzer once
# Use a lightweight model for faster results, e.g., 'openai/whisper-tiny'
# For high accuracy, use 'openai/whisper-small' or 'openai/whisper-base'
# asr_pipeline = pipeline("automatic-speech-recognition", model="openai/whisper-tiny", device="cuda" if torch.cuda.is_available() else "cpu")
# sentiment_analyzer = SentimentIntensityAnalyzer()

def analyze_transcript_importance(audio_path, keyword_list=None):
    """
    Analyzes the audio track for transcription, sentiment, and keyword importance.

    Args:
        audio_path (str): Path to the audio file.
        keyword_list (list): List of keywords to search for (e.g., ['goal', 'cheer', 'amazing']).

    Returns:
        dict: Transcript, sentiment score, and keyword match status.
    """
    # Placeholder for the actual ASR and Sentiment analysis
    # NOTE: You must uncomment and initialize 'asr_pipeline' and 'sentiment_analyzer' 
    # before running this function successfully.

    # 1. Automatic Speech Recognition (ASR)
    # try:
    #     asr_result = asr_pipeline(audio_path)
    #     transcript = asr_result['text']
    # except Exception as e:
    #     print(f"ASR Error: {e}")
    #     transcript = "Transcription Failed."
    
    # Using a placeholder transcript for demonstration without running the pipeline
    transcript = "This was an absolutely amazing play! The crowd cheered loudly for the winning goal."
    
    # 2. Sentiment Analysis (using VADER)
    # sentiment_scores = sentiment_analyzer.polarity_scores(transcript)
    # positive_score = sentiment_scores['pos']
    
    # Using a placeholder for sentiment score
    positive_score = 0.65 

    # 3. Keyword Extraction
    keyword_found = False
    if keyword_list:
        transcript_lower = transcript.lower()
        for keyword in keyword_list:
            if keyword.lower() in transcript_lower:
                keyword_found = True
                break
                
    return {
        "transcript": transcript,
        "positive_sentiment_score": positive_score,
        "keyword_match": keyword_found,
        "keywords_checked": keyword_list
    }

# --- Example of usage for Text/Transcript Importance ---
audio_file_for_transcript = 'path/to/your/audio.mp3'
keywords = ['goal', 'cheer', 'explosion', 'laugh']
# transcript_data = analyze_transcript_importance(audio_file_for_transcript, keywords)
# print("\nTranscript Analysis:")
# print(transcript_data)