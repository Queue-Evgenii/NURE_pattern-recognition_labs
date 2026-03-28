import random as pyrandom
from numpy import *
from scipy.linalg import norm
#import pylab

# Here are several problem instances ("nature").  These
# generate 7D vectors with various properties.

class SevenSegments:
    def __init__(self):
        self.vs = [None] * 10
        self.vs[0] = array((1,1,1,1,1,1,0))
        self.vs[1] = array((0,1,1,0,0,0,0))
        self.vs[2] = array((1,1,0,1,1,0,1))
        self.vs[3] = array((1,1,1,1,0,0,1))
        self.vs[4] = array((0,1,1,0,0,1,1))
        self.vs[5] = array((1,0,1,1,0,1,1))
        self.vs[6] = array((1,0,1,1,1,1,1))
        self.vs[7] = array((1,1,1,0,0,0,0))
        self.vs[8] = array((1,1,1,1,1,1,1))
        self.vs[9] = array((1,1,1,1,0,1,1))
    def instance(self):
        c = pyrandom.randint(0,9)
        v = self.vs[c]
        return (v,c)

class NoisySevenSegments:
    def __init__(self):
        self.p_noise = 0.2
        self.vs = [None] * 10
        self.vs[0] = array((1,1,1,1,1,1,0))
        self.vs[1] = array((0,1,1,0,0,0,0))
        self.vs[2] = array((1,1,0,1,1,0,1))
        self.vs[3] = array((1,1,1,1,0,0,1))
        self.vs[4] = array((0,1,1,0,0,1,1))
        self.vs[5] = array((1,0,1,1,0,1,1))
        self.vs[6] = array((1,0,1,1,1,1,1))
        self.vs[7] = array((1,1,1,0,0,0,0))
        self.vs[8] = array((1,1,1,1,1,1,1))
        self.vs[9] = array((1,1,1,1,0,1,1))
    def instance(self):
        c = pyrandom.randint(0,len(self.vs)-1)
        v = self.vs[c]
        flip = 1.0*(random.uniform(size=7)<self.p_noise)
        v = 1.0*(v!=flip)       
        return (v,c)

class AlienSevenSegments:
    def __init__(self):
        p_seg = 0.5
        self.vs = []
        for i in range(10):
            while 1:
                u = 1*(random.uniform(size=7)<p_seg)
                if min([1]+[norm(u-v) for v in self.vs])>0.1: break
            self.vs.append(u)
    def instance(self):
        c = pyrandom.randint(0,len(self.vs)-1)
        v = self.vs[c]
        return (v,c)

class NoisyAlienSevenSegments:
    def __init__(self):
        p_seg = 0.5
        self.p_noise = 0.2
        self.vs = []
        for i in range(10):
            while 1:
                u = 1.0*(random.uniform(size=7)<p_seg)
                if min([1]+[norm(u-v) for v in self.vs])>0.1: break
            self.vs.append(u)
    def instance(self):
        c = pyrandom.randint(0,len(self.vs)-1)
        v = self.vs[c]
        flip = 1.0*(random.uniform(size=7)<self.p_noise)
        v = 1.0*(v!=flip)       
        return (v,c)

# Here is a completely different kind of problem instance.  This one
# generates 2D vectors.

class Mixture:
    def __init__(self):
        self.mean0 = random.uniform(size=2)
        self.mean1 = random.uniform(size=2)
    def instance(self):
        if random.uniform()<0.5:
            c = 0
            mean = self.mean0
        else:
            c = 1
            mean = self.mean1
        v = random.uniform(size=2)+mean
        return (v,c)

# Here's a simple example of generating a mixture and then displaying
# it as a scatterplot.  Look at the documentation for matplotlib and
# pylab to see how this works.

def show_mixture():
    m = Mixture()
    samples = [m.instance() for i in range(1000)]
    pylab.scatter([s[0][0] for s in samples],[s[0][1] for s in samples])
    pylab.show()

# A mock implementation of a classifier; it just returns random results.

class MockClassifier:
    def train(self,v,c):
        pass
    def classify(self,v):
        return pyrandom.randint(0,9)

# Evaluate a classifier after off-line training.  Call it with
# factories (constructors) for nature and classifier.

def evaluate(nature_factory,classifier_factory):
    nature = nature_factory()
    classifier = classifier_factory()

    # training phase
    ntrain = 10000
    for i in range(ntrain):
        v,actual = nature.instance()
        classifier.train(v,actual)
        # test phase
    ntest = 1000
    loss = 0
    for i in range(ntest):
        v,actual = nature.instance()
        predicted = classifier.classify(v)
        if actual!=predicted:
            loss += 1
    return loss/float(ntest)

# Evaluate a classifier during on-line training.  Call it with
# factories (constructors) for nature and classifier.

def evaluate_online(nature_factory,classifier_factory):
    nature = nature_factory()
    classifier = classifier_factory()

    nsamples = 1000
    loss = 0
    for i in range(nsamples):
        v,actual = nature.instance()
        predicted = classifier.classify(v)
        if actual!=predicted:
            loss += 1
        classifier.train(v,actual)
    return loss/float(nsamples)

def simple_test(classifier_factory):
    print("=== off-line ===")
    print("SevenSegments", evaluate(SevenSegments,classifier_factory))
    print("NoisySevenSegments", evaluate(NoisySevenSegments,classifier_factory))
    print("AlienSevenSegments", evaluate(AlienSevenSegments,classifier_factory))
    print("NoisyAlienSevenSegments", evaluate(NoisyAlienSevenSegments,classifier_factory))
    print("=== on-line ===")
    print("SevenSegments", evaluate_online(SevenSegments,classifier_factory))
    print("NoisySevenSegments",evaluate_online(NoisySevenSegments,classifier_factory))
    print("AlienSevenSegments",evaluate_online(AlienSevenSegments,classifier_factory))
    print("NoisyAlienSevenSegments",evaluate_online(NoisyAlienSevenSegments,classifier_factory))

#simple_test(MockClassifier)

