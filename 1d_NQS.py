import numpy as np
import tensorflow as tf

np.random.seed(0)
tf.set_random_seed(0)

NX = 64
NP = 64
NSAMPLE = 1024
U = 1
J = -1

class Network:
    hidden_units = 256

    def __init__(self):
        self.prepare_model()
        self.prepare_session()

    def prepare_model(self):
        n1 = Network.hidden_units
        x = tf.placeholder(tf.float32, [None, NX])
        w1 = tf.Variable(tf.truncated_normal([NX, n1]) * 0.1)
        b1 = tf.Variable(tf.zeros([n1]))
        hidden = tf.nn.tanh(tf.matmul(x, w1) + b1)
        w0 = tf.Variable(tf.truncated_normal([n1, 1]) * 0.1)
        output = tf.matmul(hidden, w0)

        eloc = tf.placeholder(tf.float32, [None, 1])
        ene = tf.reduce_mean(eloc)
        loss = tf.reduce_sum(output * (eloc - ene))
        train_step = tf.train.AdamOptimizer().minimize(loss)

        self.x, self.output = x, output
        self.eloc, self.ene, self.loss = eloc, ene, loss
        self.train_step = train_step

    def prepare_session(self):
        sess = tf.Session()
        sess.run(tf.global_variables_initializer())
        self.sess = sess

    def forward(self, num):
        return self.sess.run(self.output, feed_dict={self.x:num}).ravel()

    def optimize(self, state, eloc):
        eloc = eloc.reshape(NSAMPLE, 1)
        self.sess.run(self.train_step,
                      feed_dict={self.x:state.num, self.eloc:eloc})



class SampledState:
    thermalization_n = 1024

    def __init__(self, net):
        self.num = np.zeros(NSAMPLE * NX)
        self.num = self.num.reshape(NSAMPLE, NX)
        for i in range(NSAMPLE):
            for j in range(NP):
                self.num[i][j%NX] += 1
        self.lnpsi = net.forward(self.num)

    def try_flip(self, net):
        num_tmp = np.copy(self.num)
        for i in range(NSAMPLE):
            p0 = np.random.randint(NX)
            p1 = np.random.randint(NX)
            if num_tmp[i][p0] > 0 and p0 != p1:
                num_tmp[i][p0] -= 1
                num_tmp[i][p1] += 1
        lnpsi_tmp = net.forward(num_tmp)
        r = np.random.rand(NSAMPLE)
        isflip = r < np.exp(2 * (lnpsi_tmp - self.lnpsi))
        for i in range(NSAMPLE):
            if isflip[i]:
                self.num[i] = num_tmp[i]
                self.lnpsi[i] = lnpsi_tmp[i]

    def thermalize(self, net):
        for i in range(SampledState.thermalization_n):
            self.try_flip(net)

#-----------------------------------

def LocalEnergy(net, state):
    st = np.zeros((NSAMPLE, NX, 2, NX))
    st += state.num.reshape(NSAMPLE, 1, 1, NX)
    for b in range(NSAMPLE):
        for j in range(NX):
            if state.num[b][j] > 0:
                st[b][j][0][j] -= 1
                st[b][j][0][(j+1)%NX] += 1
                st[b][j][1][j] -= 1
                st[b][j][1][(j-1+NX)%NX] += 1
    st = st.reshape(NSAMPLE * NX * 2, NX)
    lnpsi2 = net.forward(st).reshape(NSAMPLE, NX, 2)
    eloc = np.zeros(NSAMPLE)
    for b in range(NSAMPLE):
        onsite = hopping = 0
        for j in range(NX):
            if state.num[b][j] > 0:
                onsite += 0.5 * U * state.num[b][j] * (state.num[b][j] - 1)
                hopping += J * np.sqrt(state.num[b][j]
                                       * (state.num[b][(j+1)%NX] + 1)) \
                    * np.exp(lnpsi2[b][j][0] - state.lnpsi[b])
                hopping += J * np.sqrt(state.num[b][j]
                                       * (state.num[b][(j-1+NX)%NX] + 1)) \
                    * np.exp(lnpsi2[b][j][1] - state.lnpsi[b])
        eloc[b] = onsite + hopping
    return eloc

# -------------- main -----------------

net = Network()

state = SampledState(net)
state.thermalize(net)

counter = 0
while True:
    for i in range(32):
        state.try_flip(net)
    eloc = LocalEnergy(net, state)
    net.optimize(state, eloc)
    if counter % 10 == 0:
        print(counter, eloc.mean(), flush=True)
    counter += 1


