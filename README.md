Multimodal Elephant Detection and Wildlife Monitoring System
Table of Contents
1. Project Overview
2. Objectives
3. Key Features
4. System Architecture
5. Hardware Requirements
6. Software and Technologies
7. Repository Structure
8. Raspberry Pi Setup
9. Download the Repository
10. Python Environment Setup
11. Environment Configuration
12. Telegram Bot Configuration
13. Google Drive Configuration
14. Acoustic Detection Module
15. Dataset Preparation
16. Custom CNN Training
17. YAMNet Model
18. Running Acoustic Detection
19. Visual Detection Module
20. Running Visual Detection
21. GPIO Configuration
22. Multimodal Integration
23. Detection and Alert Mechanism
24. Troubleshooting
25. Project Results
26. Applications
27. Current Limitations
28. Future Improvements
29. Credits and Acknowledgments
30. Licensing
31. Project Status
1. Project Overview
The Multimodal Elephant Detection and Wildlife Monitoring System is an edge AI-based wildlife monitoring solution designed to detect elephants using both visual and acoustic information.
The system integrates computer vision, deep learning, digital signal processing, embedded systems and IoT communication on a Raspberry Pi 4 platform.
Visual detection is performed using the YOLO11n object detection model optimized in NCNN format, while acoustic detection combines a custom Convolutional Neural Network (CNN) with the pretrained YAMNet audio classification model.
When an animal of interest is detected, the system generates remote Telegram notifications. The visual detection module also activates a GPIO-based warning indicator.
The project aims to support early wildlife detection and reduce potential human-elephant conflicts near agricultural fields, forest boundaries and human settlements.
2. Objectives
Develop an automated elephant detection system.
Implement visual detection using YOLO.
Implement animal sound classification using deep learning.
Deploy machine learning models on Raspberry Pi 4.
Execute acoustic and visual detection simultaneously.
Provide remote alerts through Telegram.
Implement GPIO-based local warning indications.
Explore complementary detection methods under different environmental conditions.
3. Key Features
Real-time camera-based object detection.
Acoustic classification of five animal categories.
Custom CNN-based audio classification.
Pretrained YAMNet audio classification.
TensorFlow Lite-based audio inference.
NCNN-based visual inference.
Google Drive-based audio file acquisition.
Telegram alert notifications.
GPIO-based warning indicator.
Configurable visual detection confidence threshold.
Alert cooldown mechanism.
Parallel execution of audio and visual detection.
Secure credential configuration using environment variables.
4. System Architecture
```mermaid
flowchart TD
R[Raspberry Pi 4] --> M[Multimodal Launcher]
    M -.-> A[Visual Detection Module]
    M -.-> B[Acoustic Detection Module]
    C[Camera Input] --> A
    A --> D[OpenCV Frame Processing] --> E[YOLO11n NCNN Inference] --> F{Elephant Detected?}
    G[Google Drive Audio Recordings] --> B --> H[Audio Preprocessing]
    H --> I[Custom CNN - TFLite]
    H --> J[YAMNet - TFLite]
    I --> K[Confidence Score Comparison]
    J --> K
    K --> L{Animal of Interest?}
    F -->|Yes| N[GPIO17 Warning Indicator]
    F -->|Yes| P[Telegram Bot API]
    L -->|Yes| P
    F -->|No| Q[Continue Visual Monitoring]
    L -->|No| S[Continue Audio Monitoring]
    P --> T[Remote User Notification]

    classDef system fill:#334155,stroke:#64748b,color:#fff
    classDef visual fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef audio fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef alert fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f
class R,M system
    class A,C,D,E,Q visual
    class B,G,H,I,J,K,S audio
    class N,P,T alert
    class F,L decision
```
The acoustic and visual detection modules operate independently and concurrently on the Raspberry Pi.
Both modules can generate Telegram notifications, while GPIO control is implemented in the visual detection module.
The current implementation uses parallel multimodal detection rather than centralized sensor fusion.
5. Hardware Requirements
Component	Purpose
Raspberry Pi 4	Main processing platform
Raspberry Pi Camera or USB Camera	Visual data acquisition
Audio recording device	Animal sound acquisition
MicroSD card or USB storage	Operating system and project storage
LED	Local warning indicator
220–330 ohm resistor	LED current limiting
Jumper wires	GPIO connections
Breadboard	Hardware prototyping
Raspberry Pi power supply	System power
Internet connection	Google Drive and Telegram communication
6. Software and Technologies
Technology	Application
Python	Main programming language
Bash	Multimodal process integration
Raspberry Pi OS	Embedded operating system
Ultralytics YOLO11n	Visual object detection
NCNN	Optimized neural network inference
TensorFlow	CNN training and inference
TensorFlow Lite	Lightweight audio model deployment
YAMNet	Pretrained audio classification
Librosa	Audio signal processing
OpenCV	Image and video processing
NumPy	Numerical computations
Scikit-learn	Dataset splitting
Picamera2	Raspberry Pi camera interface
RPi.GPIO	GPIO hardware control
Telegram Bot API	Remote notifications
Google Drive	Audio file acquisition
gdown	Google Drive file downloading
7. Repository Structure
```text
Multimodal-Elephant-Detection-System/
│
├── acoustic_detection/
│   ├── dataset/
│   │   ├── Cat/
│   │   ├── Dog/
│   │   ├── Elephant/
│   │   ├── Lion/
│   │   └── Tiger/
│   │
│   ├── detect_animal.py
│   ├── train_animal_cnn.py
│   ├── animal_cnn.tflite
│   ├── yamnet.tflite
│   └── yamnet_class_map.csv
│
├── yolo/
│   ├── yolo_detect.py
│   └── yolo11n_ncnn_model/
│       ├── metadata.yaml
│       ├── model.ncnn.bin
│       └── model.ncnn.param
│
├── multimodal/
│   └── run_both.sh
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```
Folder Description
Folder	Description
acoustic_detection	Audio classification, training, datasets and audio models
yolo	Visual detection and pretrained NCNN model
multimodal	Combined audio and visual detection launcher
Important Files
File	Description
detect_animal.py	Hybrid CNN and YAMNet audio detection
train_animal_cnn.py	Custom CNN model training
animal_cnn.tflite	Trained animal sound classification model
yamnet.tflite	Pretrained audio classification model
yamnet_class_map.csv	YAMNet audio class labels
yolo_detect.py	Visual detection, GPIO and Telegram alerts
metadata.yaml	YOLO model metadata and class information
model.ncnn.bin	NCNN model weights
model.ncnn.param	NCNN network architecture
run_both.sh	Multimodal detection launcher
.env.example	Environment configuration template
.gitignore	Repository file exclusion rules
requirements.txt	Python dependency reference
8. Raspberry Pi Setup
Install a compatible 64-bit Raspberry Pi OS on the Raspberry Pi 4.
Open the terminal and update the operating system.
```bash
sudo apt update
sudo apt upgrade -y
```
Install the basic system dependencies.
```bash
sudo apt install -y git python3-pip python3-venv
```
Install the Raspberry Pi camera and GPIO dependencies.
```bash
sudo apt install -y python3-picamera2 python3-rpi.gpio
```
Install audio processing system dependencies.
```bash
sudo apt install -y ffmpeg libsndfile1
```
Restart the Raspberry Pi if required.
```bash
sudo reboot
```
9. Download the Repository
Clone the repository using Git.
```bash
git clone https://github.com/YOUR_USERNAME/Multimodal-Elephant-Detection-System.git
```
Replace YOUR_USERNAME with the repository owner's GitHub username.
Navigate to the project directory.
```bash
cd Multimodal-Elephant-Detection-System
```
Alternatively, download the repository as a ZIP file using the GitHub Code menu and extract it.
10. Python Environment Setup
The project uses separate Python virtual environments for audio and visual detection.
This helps manage the dependencies of TensorFlow and Ultralytics independently.
10.1 Audio Detection Environment
From the project root directory:
```bash
cd acoustic_detection
```
Create the virtual environment.
```bash
python3 -m venv venv
```
Activate it.
```bash
source venv/bin/activate
```
Upgrade pip.
```bash
python -m pip install --upgrade pip
```
Install audio detection dependencies.
```bash
pip install numpy librosa tensorflow scikit-learn requests gdown
```
Deactivate the environment after installation.
```bash
deactivate
cd ..
```
10.2 Visual Detection Environment
Navigate to the YOLO directory.
```bash
cd yolo
```
Create a virtual environment with access to Raspberry Pi system packages.
```bash
python3 -m venv --system-site-packages venv
```
Activate it.
```bash
source venv/bin/activate
```
Install visual detection dependencies.
```bash
python -m pip install --upgrade pip
pip install ultralytics ncnn numpy requests opencv-python
```
Deactivate the environment.
```bash
deactivate
cd ..
```
Package compatibility depends on the Raspberry Pi OS release, processor architecture and Python version. TensorFlow, OpenCV and NCNN may require compatible package versions or alternative installation methods.
11. Environment Configuration
Sensitive credentials must not be stored directly in the source code.
The repository provides a `.env.example` file as a configuration template.
From the project root directory:
```bash
cp .env.example .env
```
Open the configuration file.
```bash
nano .env
```
Configure the following variables:
```dotenv
TELEGRAM_BOT_TOKEN="your_bot_token"
TELEGRAM_CHAT_ID="your_chat_id"
DRIVE_FOLDER_ID="your_google_drive_folder_id"
```
Save the file using Ctrl+O, press Enter, and exit using Ctrl+X.
Restrict file permissions.
```bash
chmod 600 .env
```
The actual `.env` file must never be uploaded to GitHub.
Load the environment variables before running an individual detection module.
```bash
set -a
source .env
set +a
```
The multimodal launcher also loads this file automatically when present.
12. Telegram Bot Configuration
Open the Telegram application.
Search for the official BotFather bot.
Send the `/newbot` command.
Enter a name for the bot.
Enter a unique bot username.
Obtain the generated bot token.
Start a conversation with the new bot or add it to the required Telegram group.
Send a message to the bot or group.
Obtain the corresponding chat ID using the Telegram Bot API.
Store the token and chat ID in the private `.env` file.
Telegram Bot API documentation:
https://core.telegram.org/bots/api
Never publish bot tokens, private chat identifiers or credential files.
If a token is accidentally exposed, revoke it through BotFather and generate a replacement.
13. Google Drive Configuration
The acoustic detection module uses Google Drive to acquire recorded audio files.
Create a dedicated Google Drive folder.
Upload animal sound recordings in WAV format.
Obtain the folder identifier from the Google Drive folder URL.
Configure the folder identifier in the private `.env` file.
Ensure the folder is accessible to the configured download method.
The `gdown` library is used to download audio files.
The current implementation requires compatible Google Drive sharing permissions. Avoid using publicly accessible folders for sensitive recordings.
14. Acoustic Detection Module
The acoustic detection module classifies animal sounds using two machine learning models:
Custom Convolutional Neural Network.
Pretrained YAMNet model.
Supported Animal Classes
Class	Animal
0	Cat
1	Dog
2	Elephant
3	Lion
4	Tiger
The class ordering must match the deployed CNN model.
Acoustic Processing Pipeline
```mermaid
flowchart TD
A[Animal Sound Recording] --> B[Google Drive Storage] --> C[Download WAV Files] --> D[Select Unprocessed Audio]
    D --> E[Resample to 16 kHz]
    E --> F[Pad or Truncate Audio] --> G[64-Band Mel Spectrogram] --> H[Convert to Decibel Scale] --> I[Custom CNN Inference]
    E --> J[YAMNet Waveform Input] --> K[YAMNet Inference]
    I --> L[Compare Confidence Scores]
    K --> L
    L --> M[Final Animal Classification] --> N{Elephant, Lion or Tiger?}
    N -->|Yes| O[Telegram Alert Logic]
    N -->|No| P[No Alert]
    O --> Q[Move Audio to Processed Folder]
    P --> Q
    Q --> R[Update Processed History] --> S[Wait for Next Recording] --> C

    classDef system fill:#334155,stroke:#64748b,color:#fff
    classDef visual fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef audio fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef alert fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f
class A,B,C,D visual
    class E,F,G,H,I,J,K,L,M audio
    class N decision
    class O,P,Q,R,S alert
```
Audio Preprocessing
The custom CNN uses mel spectrogram features to represent audio signals in the time-frequency domain.
The deployed audio inference code uses:
Parameter	Value
Sampling frequency	16 kHz
Number of mel bands	64
Audio duration	3 seconds
FFT size	1024
Target spectrogram frames	126
Input tensor shape	1 × 64 × 126 × 1
YAMNet receives waveform samples for its audio classification process.
The current hybrid classification method compares candidate confidence scores from the two models.
This is a score-selection approach rather than a calibrated probability fusion algorithm.
15. Dataset Preparation
The animal sound dataset is organized into five folders.
```text
dataset/
├── Cat/
├── Dog/
├── Elephant/
├── Lion/
└── Tiger/
```
Each folder contains audio recordings belonging to the corresponding animal class.
WAV format is used for the training and detection pipeline.
For improved training quality, the dataset should contain:
Correctly labelled recordings.
Diverse animal vocalizations.
Different recording environments.
Multiple recording distances.
Representative background noise.
Balanced class distributions where possible.
Only audio recordings with appropriate redistribution permissions should be included in the repository.
16. Custom CNN Training
The custom CNN is trained using mel spectrogram representations of animal sounds.
Training Workflow
```mermaid
flowchart TD
    A[Animal Audio Dataset] --> B[Load Audio Files]
    B --> C[Resample to 16 kHz]
    C --> D[Pad or Truncate Audio]
    D --> E[Extract Mel Spectrogram]
    E --> F[Convert to Decibel Scale]
    F --> G[Prepare Input Tensors]
    G --> H[Training and Testing Split]
    H --> I[CNN Training]
    I --> J[Model Evaluation]
    J --> K[TensorFlow Lite Conversion]
    K --> L[animal_cnn.tflite]
```
CNN Architecture
The training script implements a convolutional neural network using:
Convolutional layers with 32 and 64 filters.
ReLU activation functions.
Max pooling layers.
Flatten layer.
Dense layer with 128 neurons.
Softmax output layer for five animal classes.
```mermaid
flowchart TD
A["Input: Mel Spectrogram 64 x 126 x 1"] --> B["Conv2D: 32 Filters, 3 x 3, ReLU"] --> C["MaxPooling2D: 2 x 2"]
    C --> D["Conv2D: 64 Filters, 3 x 3, ReLU"] --> E["MaxPooling2D: 2 x 2"] --> F["Flatten: 26880 Features"]
    F --> G["Dense: 128 Neurons, ReLU"] --> H["Dense: 5 Neurons, Softmax"]
    H --> I[Cat]
    H --> J[Dog]
    H --> K[Elephant]
    H --> L[Lion]
    H --> M[Tiger]

    classDef system fill:#334155,stroke:#64748b,color:#fff
    classDef visual fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef audio fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef alert fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f
class A,C,E visual
    class B,D audio
    class F,G decision
    class H,I,J,K,L,M alert
```
CNN Layer Configuration
Layer	Output Shape (excluding batch)
Input	64 x 126 x 1
Conv2D - 32 filters	62 x 124 x 32
MaxPooling2D	31 x 62 x 32
Conv2D - 64 filters	29 x 60 x 64
MaxPooling2D	14 x 30 x 64
Flatten	26880
Dense	128
Softmax	5
These dimensions describe the training architecture, not a verified inspection of the deployed model.
Training Configuration
Parameter	Value
Sampling frequency	16 kHz
Training audio duration	4 seconds
Mel bands	64
Training data	80%
Testing data	20%
Epochs	20
Batch size	8
Optimizer	Adam
Loss function	Sparse categorical cross-entropy
Output format	TensorFlow Lite
Run the Training Script
Navigate to the audio module.
```bash
cd acoustic_detection
source venv/bin/activate
```
Run the training program.
```bash
python train_animal_cnn.py
```
The program loads the dataset, extracts audio features, trains the CNN, evaluates the model and exports a TensorFlow Lite model.
Expected output:
```text
animal_cnn.tflite
```
Important: Back up the existing trained model before retraining.
The current training and inference scripts use different audio durations and spectrogram preprocessing settings. These parameters must be aligned before relying on a newly trained model for deployment.
17. YAMNet Model
YAMNet is a pretrained audio classification model developed by Google.
It provides classification capabilities across 521 AudioSet sound event classes.
The project uses:
```text
yamnet.tflite
yamnet_class_map.csv
```
YAMNet complements the custom CNN by providing pretrained audio event classification capabilities.
Official model documentation:
https://www.tensorflow.org/hub/tutorials/yamnet
18. Running Acoustic Detection
From the project root, load the environment variables.
```bash
set -a
source .env
set +a
```
Navigate to the audio detection folder.
```bash
cd acoustic_detection
source venv/bin/activate
```
Start acoustic detection.
```bash
python detect_animal.py
```
The program:
Downloads available audio recordings.
Identifies unprocessed WAV files.
Preprocesses audio signals.
Performs custom CNN inference.
Performs YAMNet inference.
Selects the final animal classification.
Generates Telegram notifications for configured animals of interest.
Manages processed recordings.
Continues monitoring for new recordings.
The current audio module is designed around downloaded audio files rather than direct continuous microphone streaming.
19. Visual Detection Module
The visual detection module uses YOLO11n for object detection.
The model is exported in NCNN format for deployment on Raspberry Pi.
Model Information
Parameter	Description
Model	YOLO11n
Developer	Ultralytics
Dataset	COCO
Object classes	80
Elephant class ID	20
Model format	NCNN
Model input resolution	640 × 640
Camera resolution	1280 × 720
Default confidence threshold	0.5
NCNN Model Files
```text
yolo11n_ncnn_model/
├── metadata.yaml
├── model.ncnn.bin
└── model.ncnn.param
```
All three model files should be retained in the model directory.
Visual Detection Workflow
```mermaid
flowchart TD
A[Initialize Visual Detection] --> B[Load YOLO11n NCNN Model] --> C[Initialize Camera and GPIO] --> D[Capture Video Frame]
    D --> E[YOLO Model Inference] --> F[Extract Bounding Boxes and Classes] --> G[Apply Confidence Threshold] --> H{Elephant Detected?}
    H -->|Yes| I[Activate GPIO17] --> J[Telegram Alert with Cooldown]
    H -->|No| K[Deactivate GPIO17]
    J --> L[Display Bounding Boxes and FPS]
    K --> L
    L --> M{Stop Requested?}
    M -->|No| D
    M -->|Yes| N[Release Camera Resources] --> O[GPIO Cleanup] --> P[End]

    classDef system fill:#334155,stroke:#64748b,color:#fff
    classDef visual fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef audio fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef alert fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f
class A,B,C,D visual
    class E,F,G,L audio
    class H,M decision
    class I,J,K,N,O,P alert
```
20. Running Visual Detection
From the project root, load the environment variables.
```bash
set -a
source .env
set +a
```
Navigate to the YOLO directory.
```bash
cd yolo
source venv/bin/activate
```
Raspberry Pi Camera
```bash
python yolo_detect.py \
    --model=yolo11n_ncnn_model \
    --source=picamera0 \
    --resolution=1280x720 \
    --thresh=0.5
```
USB Camera
```bash
python yolo_detect.py \
    --model=yolo11n_ncnn_model \
    --source=usb0 \
    --resolution=1280x720 \
    --thresh=0.5
```
Image Detection
```bash
python yolo_detect.py \
    --model=yolo11n_ncnn_model \
    --source=elephant.jpg \
    --thresh=0.5
```
Video Detection
```bash
python yolo_detect.py \
    --model=yolo11n_ncnn_model \
    --source=wildlife.mp4 \
    --thresh=0.5
```
Command-Line Arguments
Argument	Purpose
--model	Model file or model directory
--source	Image, video, image folder or camera input
--resolution	Display or camera resolution
--thresh	Minimum detection confidence
--record	Enable supported video recording
The visual module uses OpenCV display windows and may require a graphical desktop environment.
21. GPIO Configuration
The visual detection module uses BCM GPIO17 as the warning output.
Hardware Connection Diagram
```mermaid
flowchart TD
P[USB-C Power Supply] --> R[Raspberry Pi 4]
    C[Raspberry Pi Camera] -->|CSI Interface| R
    N[Wi-Fi or Ethernet] <-->|Network| R
    R -->|GPIO17 - Pin 11| S[330 Ohm Resistor] --> L[LED Anode] --> G[LED Cathode]
    G -->|GND - Pin 6| R
    N <--> D[Google Drive]
    N <--> T[Telegram Bot API]

    classDef system fill:#334155,stroke:#64748b,color:#fff
    classDef visual fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef audio fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef alert fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f
class R,P,C alert
    class N,D,T visual
    class S,L,G decision
```
LED Connection
Raspberry Pi Pin	Connection
GPIO17 — Physical Pin 11	Resistor and LED anode
GND — Physical Pin 6	LED cathode
Connection diagram:
```text
GPIO17 (Pin 11)
       |
  220–330 ohm
    Resistor
       |
      LED
       |
GND (Pin 6)
```
When an elephant is detected, GPIO17 is activated.
When no elephant is detected, the warning indicator is deactivated.
Use a suitable driver circuit for higher-power warning devices such as sirens or relays. Do not connect high-current devices directly to Raspberry Pi GPIO pins.
22. Multimodal Integration
The `run_both.sh` script integrates the acoustic and visual detection modules.
It performs the following operations:
Identifies the project root directory.
Configures the audio and visual module paths.
Loads private environment variables.
Verifies the required scripts.
Verifies the Python virtual environments.
Verifies the NCNN model directory.
Launches acoustic detection.
Waits briefly before launching visual detection.
Executes both detection modules concurrently.
Monitors the detection processes.
Terminates the processes when the system is stopped.
Multimodal Execution Flowchart
```mermaid
flowchart TD
A[Execute run_both.sh] --> B[Identify Project Directory] --> C[Load Environment Variables] --> D[Validate Scripts, Environments and Model] --> E{Validation Successful?}
    E -->|No| F[Display Error and Exit]
    E -->|Yes| G[Launch Audio Detection] --> H[Wait 5 Seconds] --> I[Launch YOLO Detection]
    G -.-> J[Audio Detection Process] --> L[Independent Audio Alerts]
    I -.-> K[Visual Detection Process] --> M[Independent Visual Alerts and GPIO]
    I --> N[Monitor Background Processes] --> O{Process Exits or Stop Signal?}
    O -->|No| N
    O -->|Yes| P[Terminate Detection Processes] --> Q[Stop Monitoring]

    classDef system fill:#334155,stroke:#64748b,color:#fff
    classDef visual fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef audio fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef alert fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f
class A,B,C,D,H,N system
    class G,J,L audio
    class I,K,M visual
    class E,O decision
    class F,P,Q alert
```
Run the Complete System
Navigate to the project root directory.
```bash
cd Multimodal-Elephant-Detection-System
```
Make the launcher executable.
```bash
chmod +x multimodal/run_both.sh
```
Start the complete system.
```bash
bash multimodal/run_both.sh
```
Both detection modules will be launched using their respective Python virtual environments.
Press Ctrl+C to stop the system.
23. Detection and Alert Mechanism
The system supports two complementary detection methods.
Detection Mode	Input	Output
Acoustic detection	Audio recordings	Animal classification and Telegram alerts
Visual detection	Camera frames	Bounding boxes, GPIO warning and Telegram alerts
Either module can independently generate a notification when its detection conditions are satisfied.
A cooldown mechanism is used in the configured detection scripts to reduce repeated Telegram notifications.
The modules do not currently share a centralized alert cooldown, so duplicate alerts may occur.
24. Troubleshooting
Problem	Possible Solution
ModuleNotFoundError	Activate the correct virtual environment and install the missing dependency
Camera not detected	Check camera connection and Picamera2 configuration
NCNN model not found	Verify the model directory and its files
TensorFlow installation fails	Check Python version and ARM64 package compatibility
Telegram alert not received	Verify bot token, chat ID, permissions and internet connection
Google Drive download fails	Verify folder ID and sharing permissions
GPIO error	Check GPIO numbering, permissions and hardware connections
OpenCV display error	Run using a graphical desktop environment
Audio classification is inaccurate	Verify dataset quality and preprocessing compatibility
Launcher cannot find Python	Create the virtual environments in the expected directories
Shell script execution error	Verify Bash compatibility and Unix LF line endings
25. Project Results
The project implements:
Camera-based elephant detection using YOLO.
Animal sound classification using CNN and YAMNet.
TensorFlow Lite model deployment.
NCNN-based visual inference.
GPIO warning control.
Telegram-based remote notifications.
Parallel execution of audio and visual detection.
Experimental Results
Actual measured results should be documented using the following parameters:
Performance Metric	Measured Value
CNN test accuracy	To be documented
Audio inference time	To be documented
Visual detection FPS	To be documented
Visual inference latency	To be documented
Telegram alert latency	To be documented
False detection rate	To be documented
Project photographs, detection screenshots, training results and Telegram notification demonstrations will be added after verification.
26. Applications
Wildlife monitoring.
Human-elephant conflict mitigation research.
Agricultural field monitoring.
Forest boundary monitoring.
Remote animal detection.
Edge AI research.
Embedded machine learning applications.
IoT-based environmental monitoring.
27. Current Limitations
Visual detection depends on camera visibility and environmental conditions.
Audio classification can be affected by background noise.
The pretrained YOLO model is not specifically trained on local wildlife environments.
Google Drive-based audio acquisition introduces network and polling delays.
Telegram notifications require internet connectivity.
Audio and visual detection operate independently.
Confidence scores from CNN and YAMNet are not calibrated against each other.
Training and inference preprocessing require alignment.
Raspberry Pi processing resources limit model complexity.
Field detection reliability and operational safety have not been fully validated.
The system is a research and engineering prototype and should not be relied upon as the sole warning mechanism for wildlife encounters.
28. Future Improvements
Direct real-time microphone input.
Centralized multimodal sensor fusion.
Shared alert cooldown and duplicate alert prevention.
Custom YOLO training using elephant-specific datasets.
Improved low-light and nighttime detection.
Thermal camera integration.
Noise reduction and acoustic filtering.
Model quantization and inference optimization.
Offline notification and event logging.
Web-based monitoring dashboard.
GPS-based event location reporting.
Solar-powered remote deployment.
Comprehensive field testing and performance evaluation.
29. Credits and Acknowledgments
This project integrates several open-source frameworks and pretrained machine learning models.
Ultralytics YOLO: https://github.com/ultralytics/ultralytics
Ultralytics Documentation: https://docs.ultralytics.com/
NCNN: https://github.com/Tencent/ncnn
TensorFlow: https://www.tensorflow.org/
YAMNet: https://www.tensorflow.org/hub/tutorials/yamnet
Librosa: https://librosa.org/
OpenCV: https://opencv.org/
Raspberry Pi: https://www.raspberrypi.com/
Telegram Bot API: https://core.telegram.org/bots/api
The custom CNN training, animal classification workflow, visual monitoring integration, GPIO warning logic and multimodal launcher form the project-specific implementation.
30. Licensing
The repository incorporates third-party models, frameworks and libraries that are subject to their respective licensing terms.
The included Ultralytics YOLO model metadata identifies the AGPL-3.0 license.
Ultralytics licensing information:
https://www.ultralytics.com/license
Dataset recordings must comply with their original usage and redistribution permissions.
The repository's final license must be compatible with the incorporated third-party components.
31. Project Status
Research and development prototype.
Core detection modules and integration scripts are included. Dependency compatibility, reproducibility, complete system execution and field performance require further validation.
---
Multimodal Elephant Detection and Wildlife Monitoring System
Edge AI | Computer Vision | Digital Signal Processing | Embedded Systems | Deep Learning | IoT
