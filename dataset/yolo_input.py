"""V8Parser + V8ParserExtended."""
from dataset.parser import Parser

class V8Parser(Parser):
    def parse(self, decoded_tensors):
        return decoded_tensors
        
class V8ParserExtended(V8Parser):
    def parse(self, decoded_tensors):
        return decoded_tensors
