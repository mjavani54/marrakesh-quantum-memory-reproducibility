OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg readout[2];
x q[0];
x q[1];
barrier q;
measure q[0] -> readout[0];
measure q[1] -> readout[1];
