# Build on Arduino VENTUNO Q:
#   make
# For an SDK outside /usr/include/QNN: make QNN_INC=/path/to/include/QNN
QNN_H ?= .
QNN_INC ?= /usr/include/QNN
CFLAGS = -O2 -Wall -Wno-unused-function -I$(QNN_H) -I$(QNN_INC)

all: npu_worker

npu_worker: npu_worker.c qnn.h
	gcc $(CFLAGS) -o $@ $< -ldl -lm

clean:
	rm -f npu_worker
