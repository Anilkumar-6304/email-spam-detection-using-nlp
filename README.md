# MailSentinel – FastAPI UI

## Run
1. Extract this ZIP.
2. Open a terminal in the `MailSentinel_FastAPI_UI` folder.
3. Install dependencies:
   `pip install -r requirements.txt`
4. Start the app:
   `python main.py`
5. Open http://127.0.0.1:8000

## Model integration
Copy your trained model files into `model/`:
- `spam_classifier.pkl`
- `tfidf_vectorizer.pkl`

The classifier should return `1` for spam and `0` for ham, and the vectorizer must be the one used during training. The app displays a clear error until both files are present.

## Pages
- `/` Login
- `/signup` Sign up
- `/dashboard` Dashboard
- `/analyzer` Email analyzer
- `/insights` Model insights
- `/settings` Settings

Note: The login and signup screens in this starter are UI pages only; authentication and user storage are not implemented.
