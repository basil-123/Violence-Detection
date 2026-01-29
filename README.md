# 🛡️ Integrated Attendance Monitoring & Violence Detection System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![React](https://img.shields.io/badge/React-18-blue?logo=react&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Backend-black?logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> **A smart AI-driven surveillance system that automates classroom attendance and detects violent behavior in real-time.**

---

## 📖 Overview

This project is a **dual-purpose security and administrative system** designed for educational institutions. It leverages **Deep Learning (Inception I3D)** to analyze video feeds for violent activity (such as fighting) while simultaneously using **Facial Recognition** to automate student attendance.

When violence is detected, the system instantly triggers an alert via **Twilio SMS** to security personnel or faculty, ensuring a rapid response.

## ✨ Key Features

- **👊 Real-time Violence Detection**: Utilizes the **Inception I3D** deep learning model to classify video frames as "Violence" or "Non-Violence" with high accuracy.
- **📸 Automated Attendance**: Detects and recognizes student faces from the CCTV feed, logging their attendance into an **SQLite** database.
- **🚨 Instant SMS Alerts**: Integrated with **Twilio API** to send immediate warnings when a fight is detected.
- **📊 Faculty Dashboard**: A user-friendly **React** interface for viewing live status, attendance logs, and alert history.
- **🔐 Secure & Local**: Data is processed locally to ensure privacy and low latency.

---

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **AI Model** | TensorFlow, Keras, Inception I3D, OpenCV |
| **Backend** | Python, Flask |
| **Frontend** | React.js, Tailwind CSS |
| **Database** | SQLite |
| **Notifications** | Twilio API |

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.8+
- Node.js & npm (for the frontend)
- **Git Large File Storage (LFS)** (Required for the AI model)

### 1. Clone the Repository
Because this repo contains large model weights (`.h5` files), you **must** use Git LFS.

```bash
# Install Git LFS (if you haven't already)
git lfs install

# Clone the repo
git clone [https://github.com/basil-123/Violence-Detection.git](https://github.com/basil-123/Violence-Detection.git)
cd Violence-Detection
