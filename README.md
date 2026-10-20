Fake News Detection System — Full Stack
Overview
The Fake News Detection System is a full-stack web application developed to identify potentially misleading news content using Natural Language Processing (NLP). The application combines a React.js frontend with a Python FastAPI backend to provide an interface for submitting news content and viewing detection results.
Features
News Analysis: Designed to analyse news content for potential misinformation.
Interactive User Interface: React.js frontend for user interaction.
REST API: FastAPI backend for communication between the frontend and the detection system.
NLP Integration: Uses Natural Language Processing techniques for text classification.
Full-Stack Architecture: Separate frontend and backend components.
Technology Stack
Component	Technology
Frontend	React.js, JavaScript, HTML, CSS
Backend	Python, FastAPI
AI / NLP	Natural Language Processing
API	REST API
Package Management	npm, pip
Project Structure
```text
Fake-News-Full-Stack/
├── backend/
│   └── Backend source files
├── frontend/
│   └── Frontend source files
├── package-lock.json
└── README.md
```
Getting Started
Prerequisites
Python 3.x
Node.js and npm
Git
Installation
1. Clone the repository
```bash
git clone https://github.com/hemantparantha/Fake-News-Full-Stack.git
cd Fake-News-Full-Stack
```
2. Set up the backend
Navigate to the backend directory:
```bash
cd backend
```
Install the Python dependencies listed in the project's dependency file, then start the FastAPI application using the entry point configured in the project.
3. Set up the frontend
Open a separate terminal and navigate to the frontend directory:
```bash
cd frontend
npm install
```
Start the frontend using the development command configured in the project's `package.json`.
> **Note:** The exact backend startup command, dependency installation command, and frontend start command depend on the files included in each directory.
How It Works
The user interacts with the frontend.
News content is submitted for analysis.
The backend processes requests through the API.
The NLP component analyses the text.
The application presents the available detection result to the user.
Project Status
This repository contains the frontend and backend components of the project. Deployment has not been completed.
Author
Hemant Parantha
GitHub: @hemantparantha
---
This project was developed for learning and demonstrating full-stack web development and NLP-based text classification.
