# this file is used for the document injection.
from pypdf import PdfReader
from langchain_core.documents import Document
from pathlib import Path
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
nltk.download("punkt")
import re


class Injector():
    def __init__(self, pdf_name, chunk_overlap=10):

        
        self.pdf_name = pdf_name
        self.path = f"{Path(__file__).resolve().parent.parent}/pdfs/{self.pdf_name}"
        self.chunk_overlap = chunk_overlap
        self.pages = []
        self.clean_text = []
        self.chunks = []
        self._reader()
        self._clean()
        self._chunking()



    def _reader(self):
        try:
            reader_object = PdfReader(self.path)
            print("[INFO] Reading pdf")
            print("[INfO] Reading", len(reader_object.pages), "pages.")
            for i in range(len(reader_object.pages)):
                page = reader_object.pages[i]
                text = page.extract_text()
                page_text = Document(page_content= text, metadata = {"file_name": self.pdf_name,"page_number:":(i+1)})
                self.pages.append(page_text)
        except Exception as e:
            print("[INFO]", e)

    def _clean(self):
        """
        Here we are going to perform word based chunking,  
        In the future work it would be better to try **token-based** chunking
        """
        if len(self.pages)==0:
            self._reader()
        for page in self.pages:
            words = word_tokenize(page.page_content)
            cleaned_words = [re.sub(r'[^\w\s.]', '', word) for word in words]
            text = " ".join([word for word in cleaned_words if len(word)>0])
            page_number = page.metadata["page_number:"]
            self.clean_text.append({"text":text, "page_number":page_number})

    def _chunking(self):
        if len(self.clean_text) == 0:
            self._clean()
        for text in self.clean_text:
            sentences = sent_tokenize(text["text"])
            page_number = text["page_number"]
            self.chunks.append({"sentences": sentences, "page_number":page_number})


# TODO need to do chunking properly

injector = Injector("time_machine.pdf")

chunks = injector.chunks

print(chunks[0])