# SignBridge

Bridging Hands. Building Understanding.

SignBridge is a student project developed to explore how artificial intelligence and computer vision can make communication more accessible for people who use Indian Sign Language (ISL).

The platform uses a camera to track hand movements, provides sign recognition feedback, converts recognised signs into text and supports speech-based communication. It also includes interactive learning and personal sign-training features.

## Project Features

- **Real-Time Sign Recognition:** Tracks hand movements through a webcam.
- **Gesture-to-Text:** Displays recognised signs as text.
- **Speech Output:** Reads the generated text aloud.
- **Two-Hand Detection:** Supports camera tracking of up to two hands.
- **Personal AI Trainer:** Allows users to record and practise their own sign examples.
- **Daily Practice:** Provides everyday sign-language practice.
- **Learning Mode:** Includes categories and common phrases.
- **Emergency Communication:** Provides quick access to useful emergency phrases.

## Technologies Used

- Python
- FastAPI
- MediaPipe
- Computer Vision
- HTML
- CSS
- JavaScript

## Project Structure

```text
SignBridge/
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   └── recognizer.py
│
├── frontend/
│   ├── index.html
│   ├── app.js
│   └── styles.css
│
├── data/
├── models/
├── requirements.txt
├── README.md
└── .gitignore
```

## System Requirements

Before starting the application, make sure you have:

- Python 3.10 or newer installed.
- Google Chrome or another modern web browser.
- A working webcam.
- An active internet connection to load the MediaPipe browser libraries.

## How to Install and Start the Server

Follow these steps to run SignBridge on your computer.

### Step 1: Download the Project

Download or clone the repository from GitHub.

```bash
git clone https://github.com/RituB0327/SignBridge.git
```

Open the project folder:

```bash
cd SignBridge
```

### Step 2: Create a Virtual Environment

Run:

```bash
python -m venv .venv
```

This creates an isolated Python environment for the project.

### Step 3: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
.venv\Scripts\activate
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

Install the required Python packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Start the FastAPI Server

Run the following command from the main project folder:

```bash
python -m uvicorn backend.main:app --reload
```

If everything is configured correctly, the server will start at:

```text
http://127.0.0.1:8000
```

### Step 6: Open SignBridge

Open your browser and visit:

**http://127.0.0.1:8000**

Allow camera access when your browser asks for permission.

The application is now ready to use.

## How to Use SignBridge

### 1. Real-Time Sign Recognition

1. Open the SignBridge application.
2. Navigate to the Translate section.
3. Click **Enable Camera**.
4. Allow webcam permission.
5. Keep your hand clearly visible inside the camera frame.
6. Observe the detected sign and confidence displayed on the screen.
7. Use the **Speak** button to hear the text aloud.
8. Use **Clear** to reset the sentence.

### 2. Personal ISL AI Trainer

The Personal ISL AI Trainer allows users to create their own sign examples.

1. Navigate to the AI Trainer section.
2. Select the sign you want to practise.
3. Click **Record Example**.
4. Perform the selected sign naturally in front of the camera.
5. Record approximately 3–5 examples for each sign.
6. Repeat the process for other signs.
7. Return to the Translate section and test your trained signs.

The training examples are stored in your browser's local storage. They remain available in the same browser unless its stored data is cleared. They are not automatically transferred to another device.

### 3. Daily Practice

1. Open the Daily Practice section.
2. View the selected everyday phrases.
3. Reveal the answer.
4. Practise the corresponding sign.
5. Mark your practice progress.

### 4. Learning Mode

1. Navigate to the Learn section.
2. Select a category.
3. Browse the available phrases.
4. Open a phrase card to view its practice options.
5. Use the camera practice or speech option.

### 5. Emergency Communication

1. Open the Emergency section.
2. Select an emergency phrase.
3. Tap the phrase to hear its spoken output.

## Running the Server Again

Whenever you want to use SignBridge again:

1. Open the project folder.
2. Open PowerShell or Command Prompt in that folder.
3. Activate the virtual environment.
4. Start the server using:

```bash
python -m uvicorn backend.main:app --reload
```

5. Open http://127.0.0.1:8000 in your browser.

To stop the server, press **Ctrl + C** in the terminal.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Checks server status |
| GET | `/api/signs` | Returns available sign labels |
| POST | `/api/predict` | Processes submitted hand landmarks |

API documentation is available at:

http://127.0.0.1:8000/docs

## Important Notes

- Camera access is required for live recognition and recording.
- MediaPipe browser libraries are loaded through a CDN, so an internet connection is required.
- Personal training examples are stored locally in the browser.
- Recognition results are experimental and should not be treated as certified ISL translations.
- Sign variations, lighting, camera position and recording quality can affect recognition.

## Future Scope

- Improve recognition using larger and professionally annotated ISL datasets.
- Expand the number of supported signs and phrases.
- Improve continuous gesture and sentence recognition.
- Develop more reliable two-hand sign recognition.
- Improve accessibility and usability across devices.
- Validate the application with ISL instructors and Deaf users.

## Our Vision

SignBridge represents our effort to use technology for a meaningful social purpose. We believe communication should be accessible to everyone, and we hope this project contributes to a future with fewer communication barriers.

**Bridging Hands. Building Understanding.**
