import math
class Value():
    def __init__(self, data):
        self.data = data
        self.grad = 0.0 
        self._backward = lambda: None
        self.children = ()


    def __repr__(self):
        return f"Value:(data = {self.data} | grad = {self.grad})."
    
    def __add__(self, other):
        out = Value(self.data + other.data)
        out.children = (self, other) 

        def _backward():
            self.grad += 1 * out.grad
            other.grad += 1 * out.grad
        
        out._backward = _backward
        return out
    
    def __radd__(self, other):
        return self.__add__(Value(other))
    

    def __mul__(self, other):
        out = Value(self.data * other.data)
        out.children = (self, other)
    
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        
        out._backward = _backward
        return out
        
    def __rmul__(self, other):
        return self.__mul__(Value(other))
    
    def tanh(self):
        out = Value(math.tanh(self.data))
        out.children = (self,)
        
        def _backward():
            self.grad = (1 - out.data**2) * out.grad
        
        out._backward = _backward
        return out
    
