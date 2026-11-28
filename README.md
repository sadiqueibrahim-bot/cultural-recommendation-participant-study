# Cultural Product Discovery — Cloud Test

## Contents
This package contains the current participant-facing Streamlit app,
its technical evaluation page, and the required recommendation assets.

## Run locally
Install the packages listed in requirements.txt, then run:

    streamlit run app.py

## Streamlit Cloud
1. Extract this ZIP.
2. Upload the extracted files to a GitHub repository.
3. In Streamlit Community Cloud, create an app from that repository.
4. Set the main file path to app.py.

The ZIP is a source package; Streamlit Cloud deploys from a repository.

## Participant feedback
Feedback is stored in the current Streamlit session and can be downloaded
from the app. This prototype does not use a persistent feedback database.
Download the feedback CSV before ending the session.

## Prototype note
This is a research prototype. The recommendation configuration and
prototype manifest are included with the package. Evaluation results
should be interpreted according to the documented methodology.
