# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A GitHub Release workflow that verifies and builds the distributions, then
  publishes `commandinfer` to PyPI through Trusted Publishing. A manual run
  publishes the same artifact to TestPyPI for a rehearsal.
