OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg readout[1];
barrier q;
measure q[0] -> readout[0];
