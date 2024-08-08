## Summary of available make targets:
##
## make help   -- Display this message
## make all    -- Recompute the .txt requirements files, keeping the
##                pinned package versions.  Use this after adding or
##                removing packages from the .in files.
## make update -- Recompute the .txt requirements files files from
##                scratch, updating all packages unless pinned in the
##                .in files.
ifneq ($(shell uname),Linux)
ifneq ($(shell uname),Darwin)
$(error Please use a Linux or macOS machine to build the requirements)
endif
endif

# Generate a set of .txt requirements for each of these platforms
CUDA_VERSIONS := cpu cu121

help:
	@sed -nE 's/^## ?//p' $(MAKEFILE_LIST)

constraints.txt: *.in
	./freeze.py > constraints.txt -c constraints.txt *.in

$(foreach c,$(CUDA_VERSIONS),$c/%.txt): %.in constraints.txt
	@mkdir -p $(@D)
	./freeze.py > $@ \
	  --extra-index-url=https://download.pytorch.org/whl/$(@D) \
	  -c constraints.txt $<
# Remove "+cpu" suffix, for the sake of macOS.
	$(if $(filter cpu,$(@D)), sed -i -e 's/+cpu\b//' $@)

$(CUDA_VERSIONS):
	$(MAKE) $(patsubst %.in,$@/%.txt,$(wildcard *.in))

all: constraints.txt $(CUDA_VERSIONS)
	$(info After computing requirements for multiple CUDA versions, consider running 'pip cache purge'.)

clean:
	rm -rf constraints.txt $(CUDA_VERSIONS)

update: clean all

.PHONY: help all clean update $(CUDA_VERSIONS)
