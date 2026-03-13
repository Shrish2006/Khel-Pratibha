import cv2
import mediapipe as mp
import numpy as np
import time
import os
import glob
from collections import deque

class KalmanFilter1D:
    def __init__(self, process_noise=1e-5, measurement_noise=1e-1):
        """
        Simple 1D Kalman filter for smoothing vertical position measurements
        
        Args:
            process_noise: Process noise (how much we expect the position to change)
            measurement_noise: Measurement noise (how much we trust the measurements)
        """
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        
        # State: [position, velocity, acceleration]
        self.state = np.zeros(3)
        
        # State covariance matrix
        self.covariance = np.eye(3)
        
        # Process noise matrix
        self.Q = np.eye(3) * process_noise
        
        # Measurement matrix (we only measure position)
        self.H = np.array([[1, 0, 0]])
        
        # Measurement noise
        self.R = np.eye(1) * measurement_noise
        
    def predict(self, dt=1.0):
        """Predict next state based on the current state"""
        # State transition matrix
        F = np.array([
            [1, dt, 0.5*dt*dt],
            [0, 1, dt],
            [0, 0, 1]
        ])
        
        # Predict state
        self.state = F @ self.state
        
        # Update covariance
        self.covariance = F @ self.covariance @ F.T + self.Q
        
        return self.state[0]  # Return predicted position
    
    def update(self, measurement):
        """Update state with new measurement"""
        # Innovation (measurement residual)
        y = measurement - self.H @ self.state
        
        # Innovation covariance
        S = self.H @ self.covariance @ self.H.T + self.R
        
        # Kalman gain
        K = self.covariance @ self.H.T @ np.linalg.inv(S)
        
        # Update state estimate
        self.state = self.state + K @ y
        
        # Update covariance
        self.covariance = (np.eye(3) - K @ self.H) @ self.covariance
        
        return self.state[0]  # Return updated position

class JumpHeightMeasurer:
    def __init__(self, user_height_cm=170):
        """
        Initialize the Jump Height Measurer
        :param user_height_cm: User's height in centimeters (used for pixel-to-cm conversion)
        """
        # Find first video file in directory
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.flv', '*.wmv']
        video_files = []
        for ext in video_extensions:
            video_files.extend(glob.glob(ext))
        
        if not video_files:
            raise FileNotFoundError("No video files found in the current directory")
            
        self.video_path = video_files[0]
        print(f"Using video file: {self.video_path}")
        # Initialize MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Video capture from file
        self.cap = cv2.VideoCapture(self.video_path)
        
        # Get video properties for output
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        if self.fps == 0:  # Default to 30 if FPS is 0
            self.fps = 30
            
        # Set up video writer
        self.setup_video_writer()
        
        # Window settings
        self.window_name = 'Jump Height Measurement'
        self.fullscreen = False
        
        # User parameters
        self.user_height_cm = user_height_cm
        self.pixels_per_cm = None
        
        # Jump tracking variables
        self.baseline_y = None
        self.min_y = None
        self.jump_height_cm = 0
        self.measuring = False
        self.last_jump_time = 0
        self.cooldown = 1  # Reduced from 3 to 1 second
        self.frames_above_threshold = 0
        self.jump_threshold = 3  # Reduced from 10 to 3 frames
        self.hip_positions = []  # Store recent ankle positions for smoothing
        self.kalman_filter = KalmanFilter1D(process_noise=1e-4, measurement_noise=1e-2)  # Adjusted noise parameters
        
        # New velocity tracking variables
        self.last_y = None
        self.velocity = 0
        self.velocity_threshold = 3  # pixels/frame (reduced from 5)
        self.jump_start_y = None
        self.last_frame_time = time.time()
        
        # UI settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 1
        self.font_color = (0, 255, 0)  # Green
        self.line_type = 2
        
    def calculate_pixels_per_cm(self, landmarks, frame_height):
        """
        Calculate pixels per cm using the user's height and body proportions
        """
        try:
            # Get the y-coordinates of the nose and average of both ankles
            nose = landmarks.landmark[self.mp_pose.PoseLandmark.NOSE]
            left_ankle = landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_ANKLE]
            right_ankle = landmarks.landmark[self.mp_pose.PoseLandmark.RIGHT_ANKLE]
            
            # Calculate the average ankle position
            avg_ankle_y = (left_ankle.y + right_ankle.y) / 2
            
            # Calculate the distance in pixels from nose to average ankle position
            pixel_height = abs(nose.y * frame_height - avg_ankle_y * frame_height)
            
            # Calculate pixels per cm (using the fact that the person's height is known)
            # We use 0.56 as an approximation of the ratio of nose-to-ankle height to total height
            self.pixels_per_cm = pixel_height / (self.user_height_cm * 0.56)
            print(f"Calibration complete. Pixels per cm: {self.pixels_per_cm}")
            return True
        except Exception as e:
            print(f"Calibration error: {e}")
            return False
    
    def process_frame(self, frame):
        """
        Process a single frame to detect pose and measure jump height
        """
        # Convert the BGR image to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        # Process the image and detect pose
        results = self.pose.process(image)
        
        # Draw the pose annotation on the image
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        if results.pose_landmarks:
            # Draw pose landmarks
            self.mp_draw.draw_landmarks(
                image, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
            
            try:
                # Get both ankles
                left_ankle = results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_ANKLE]
                right_ankle = results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.RIGHT_ANKLE]
                
                # Calculate average ankle position (in pixels)
                avg_ankle_y = int((left_ankle.y + right_ankle.y) * frame.shape[0] / 2)
                
                # Store recent ankle positions for smoothing
                self.hip_positions.append(avg_ankle_y)
                if len(self.hip_positions) > 5:  # Keep last 5 positions
                    self.hip_positions.pop(0)
                
                # Use Kalman filter for smoother tracking
                smoothed_ankle_y = self.kalman_filter.update(avg_ankle_y)
                
                # If we don't have a baseline yet, set it
                if self.baseline_y is None and self.pixels_per_cm is None:
                    if self.calculate_pixels_per_cm(results.pose_landmarks, frame.shape[0]):
                        self.baseline_y = smoothed_ankle_y
                        self.min_y = smoothed_ankle_y
                        print(f"Baseline set at y={self.baseline_y}")
                
                # If we have a baseline, track the highest point
                if self.baseline_y is not None and self.pixels_per_cm is not None:
                    current_time = time.time()
                    dt = current_time - self.last_frame_time
                    self.last_frame_time = current_time
                    
                    # Calculate velocity (pixels per second)
                    if self.last_y is not None and dt > 0:
                        current_velocity = (self.last_y - smoothed_ankle_y) / dt
                        # Smooth the velocity (lower alpha = more smoothing)
                        self.velocity = 0.5 * current_velocity + 0.5 * self.velocity
                    self.last_y = smoothed_ankle_y
                    
                    # Debug info
                    print(f"Y: {smoothed_ankle_y:6.1f} | Vel: {self.velocity:6.1f} px/s | Baseline: {self.baseline_y:6.1f} | Measuring: {self.measuring}")
                    
                    # Check for jump start
                    if not self.measuring and (current_time - self.last_jump_time > self.cooldown):
                        # Detect quick upward movement
                        if self.velocity > self.velocity_threshold and smoothed_ankle_y < self.baseline_y:
                            self.frames_above_threshold += 1
                            if self.frames_above_threshold >= 2:  # Require 2 consecutive frames
                                self.measuring = True
                                self.min_y = smoothed_ankle_y
                                self.jump_start_y = smoothed_ankle_y
                                print("=== JUMP DETECTED! ===")
                        else:
                            self.frames_above_threshold = max(0, self.frames_above_threshold - 1)
                    
                    # Track jump height
                    if self.measuring:
                        # Always update jump height, not just on new minimums
                        if smoothed_ankle_y < self.min_y:
                            self.min_y = smoothed_ankle_y
                        self.jump_height_cm = max(0, (self.baseline_y - self.min_y) / self.pixels_per_cm)
                        print(f"Current height: {self.jump_height_cm:.1f} cm")
                        
                        # End jump if we're going down and below start position
                        if self.velocity < 0 and smoothed_ankle_y > self.jump_start_y:
                            self.measuring = False
                            self.last_jump_time = current_time
                            print(f"=== JUMP COMPLETED: {self.jump_height_cm:.1f} cm ===")
                            self.frames_above_threshold = 0
            except Exception as e:
                print(f"Error processing ankles: {e}")
        
        # Draw UI elements
        self.draw_ui(image)
        
        return image
    
    def setup_video_writer(self):
        """Set up video writer for saving output"""
        # Create output directory if it doesn't exist
        output_dir = "output"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # Generate output filename
        input_filename = os.path.splitext(os.path.basename(self.video_path))[0]
        output_file = os.path.join(output_dir, f"{input_filename}_processed.mp4")
        
        # Define the codec and create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.output_video = cv2.VideoWriter(
            output_file, 
            fourcc, 
            self.fps, 
            (self.frame_width, self.frame_height)
        )
    
    def draw_ui(self, image):
        """Draw UI elements on the frame"""
        # Draw instructions
        cv2.putText(image, 'Processing video... Press Q to quit', 
                    (10, 30), self.font, 0.7, self.font_color, self.line_type)
        
        # Draw baseline status
        if self.baseline_y is not None:
            cv2.putText(image, f'Baseline: {self.baseline_y:.1f}px', 
                       (10, 60), self.font, 0.7, (0, 255, 0), self.line_type)
            
            # Draw current ankle position
            if self.hip_positions:
                cv2.putText(image, f'Current Y: {self.hip_positions[-1]:.1f}px', 
                           (10, 90), self.font, 0.7, (0, 255, 255), self.line_type)
            
            # Draw jump height
            height_text = f'Jump Height: {max(0, self.jump_height_cm):.1f} cm'
            cv2.putText(image, height_text, 
                       (10, 120), self.font, 0.7, self.font_color, self.line_type)
            
            # Draw measurement status
            status = 'Measuring...' if self.measuring else 'Ready for jump'
            status_color = (0, 0, 255) if self.measuring else (0, 255, 0)
            cv2.putText(image, status, 
                       (10, 150), self.font, 0.7, status_color, self.line_type)
    
    def run(self):
        """Main loop to capture and process video frames"""
        try:
            # Create window and set its size to match video dimensions
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, self.frame_width, self.frame_height)
            
            while self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Process the frame and write to output
                processed_frame = self.process_frame(frame)
                if hasattr(self, 'output_video'):
                    self.output_video.write(processed_frame)
                
                # Display the frame
                if self.fullscreen:
                    cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                else:
                    cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                
                cv2.imshow(self.window_name, processed_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):  # Quit
                    break
                elif key == ord('f'):  # Toggle fullscreen
                    self.fullscreen = not self.fullscreen
                    
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Release resources"""
        self.cap.release()
        if hasattr(self, 'output_video'):
            self.output_video.release()
        cv2.destroyAllWindows()
        self.pose.close()

if __name__ == "__main__":
    # Get user's height (in cm)
    user_height = float(input("Enter your height in cm (e.g., 175): ") or "175")
    
    # Create and run the jump height measurer
    jhm = JumpHeightMeasurer(user_height_cm=user_height)
    jhm.run()
