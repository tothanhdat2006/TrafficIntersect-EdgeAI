# Build on Arduino VENTUNO Q:
#   make QNN_INC=/home/arduino/ventunoq/c/include/QNN QNN_H=/home/arduino/ventunoq/c
QNN_H ?= ../../Buoi6/ventunoq/c
QNN_INC ?= ../../Buoi6/ventunoq/c/include/QNN
CFLAGS = -O2 -Wall -Wno-unused-function -I$(QNN_H) -I$(QNN_INC)

all: npu_worker

npu_worker: npu_worker.c
	gcc $(CFLAGS) -o $@ $< -ldl -lm

clean:
	rm -f npu_worker
