IMAGE ?= yubi-voice-audit

.PHONY: run run-local test eval

# One-command run: builds the container and audits the sample calls end-to-end.
run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

run-local:
	python -m src.demo

test:
	python -m pytest -q

eval:
	python -m src.eval.run_eval --train 6000 --test 5000
