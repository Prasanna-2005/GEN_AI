import streamlit as sl
import requests

sl.title(" CHAT-BOT ")
topic = sl.text_input("Enter a topic:", "")
if sl.button("Generate Explanation") and topic:
    with sl.spinner("Generating response..."):
        response_1 = requests.post("http://localhost:8000/generate30/invoke",
                                 json={
                                     'input':{'topic':topic}
                                 },
                                 verify=False)
        response_2 = requests.post("http://localhost:8000/generate40/invoke",
                                 json={
                                     'input':{'topic':topic}
                                 },
                                 verify=False)
        sl.write(response_1.json()['output'])
        sl.write(response_2.json()['output'])

