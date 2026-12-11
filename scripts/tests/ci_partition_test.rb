require "minitest/autorun"
require "open3"
require "yaml"
require "tmpdir"
require "fileutils"

class CiPartitionTest < Minitest::Test
  def setup
    @workflow = YAML.load_file(File.expand_path("../../.github/workflows/ci.yaml", __dir__))
    @jobs = @workflow.fetch("jobs")
  end

  def commands(job)
    @jobs.fetch(job).fetch("steps").filter_map { |step| step["run"] }
      .join("\n").gsub(/\\\s*\n\s*/, " ").gsub(/\s+/, " ")
  end

  def test_linux_shards_keep_required_checks_and_candidate_evidence
    assert_equal %w[linux_foundation linux_repro linux_engine linux_core], @jobs.fetch("linux").fetch("needs")
    assert_equal "linux-arm64", @jobs.fetch("linux").fetch("name")
    foundation = commands("linux_foundation")
    %w[pins_check.sh bench/corpus/validate.sh bindgen_check.sh coverage_inventory.sh].each do |gate|
      assert_includes foundation, gate
    end
    assert_includes commands("linux_repro"), "bash scripts/repro_check.sh --test"
    engine = commands("linux_engine")
    ["cargo test --locked -p tool-registry --all-targets", "cargo test --locked -p tool-registry --doc",
     "cargo test --locked -p mlx-ffi --all-targets -- --test-threads=1",
     "cargo test --locked -p inference-infra --all-targets", "cargo test --locked -p qwen3 --all-targets",
     "cargo test --locked -p qwen3 --doc", "cargo test --locked -p llama3 --all-targets", "cargo test --locked -p llama3 --doc", "cargo check --locked -p engine --all-targets",
     "cargo test --locked -p engine --all-targets", "cargo test --locked -p engine --doc",
     'RUSTDOCFLAGS="-D warnings" cargo doc --locked -p engine --no-deps'].each { |gate| assert_includes engine, gate }
    core = commands("linux_core")
    ["cargo clippy --locked --workspace --all-targets -- -D warnings", "cargo test --locked -p harness-core --all-targets",
     "cargo test --locked -p harness-core --doc", "cargo test --locked -p alloyd --all-targets",
     "cargo test --locked -p alloyd --doc", "bash scripts/builtin_acceptance.sh", "bash scripts/plugin_acceptance.sh",
     'ALLOY_W5_CANDIDATE="${{ github.sha }}"', 'ALLOY_W4_CANDIDATE="${{ github.sha }}"'].each do |gate|
      assert_includes core, gate
    end
    assert_equal %w[w5-linux w4-linux], @jobs.fetch("linux_core").fetch("steps")
      .filter_map { |step| step.dig("with", "name")&.split("-${{")&.first }
    @jobs.fetch("linux_core").fetch("steps").select { |step| step.dig("with", "name") }.each do |upload|
      assert_equal "error", upload.fetch("with").fetch("if-no-files-found")
    end
  end

  def test_all_events_use_hosted_native_and_package_checks
    assert_equal 1, @jobs.values.count { |job| job["runs-on"] == "macos-15" }
    %w[mac_pr_native].each do |name|
      job = @jobs.fetch(name)
      assert_equal "macos-15", job.fetch("runs-on")
      refute job.key?("if")
      refute job.key?("environment")
      assert_equal "${{ github.event.pull_request.head.sha || github.sha }}", job.fetch("env").fetch("CI_CANDIDATE")
      checkout = job.fetch("steps").find { |step| step["uses"] == "actions/checkout@v5" }.fetch("with")
      assert_equal "${{ env.CI_CANDIDATE }}", checkout.fetch("ref")
      assert_equal false, checkout.fetch("persist-credentials")
      refute_includes job.to_s, "/Volumes/"
      refute job.fetch("steps").any? { |step| step["uses"]&.start_with?("actions/cache@") }
    end
    native = commands("mac_pr_native")
    %w[approval_storage_evidence.py builtin_acceptance.sh plugin_acceptance.sh capture_position_reference.py].each { |gate| assert_includes native, gate }
    assert_includes native, "--native-parallel-packages"
    assert_includes native, "cargo test -vv --locked -p inference-infra"
    assert_includes native, 'rustup toolchain install "$pin"'
    assert_includes native, "mlx==0.32.4"
    assert_includes native, "mlx-lm==0.31.2"
    assert_includes native, "node scripts/homebrew/ci.mjs --package-only"
    assert_equal "${{ steps.installed_package.outputs.passed }}", @jobs.fetch("mac_pr_native").fetch("outputs").fetch("installed_package_passed")
    package = @jobs.fetch("mac_package")
    assert_equal ["mac_pr_native"], package.fetch("needs")
    assert_equal "${{ always() }}", package.fetch("if")
    step = package.fetch("steps").first
    [nil, "", "false", "missing"].each do |proof|
      _, status = Open3.capture2e({"NATIVE" => "success", "INSTALLED" => proof}, "bash", "-c", step.fetch("run"))
      refute status.success?
    end
    _, status = Open3.capture2e({"NATIVE" => "failure", "INSTALLED" => "true"}, "bash", "-c", step.fetch("run"))
    refute status.success?
    _, status = Open3.capture2e({"NATIVE" => "success", "INSTALLED" => "true"}, "bash", "-c", step.fetch("run"))
    assert status.success?
  end

  def test_no_workflow_can_dispatch_to_a_local_runner
    Dir[File.expand_path("../../.github/workflows/*.{yml,yaml}", __dir__)].each do |path|
      YAML.load_file(path).fetch("jobs").each_value do |job|
        refute_includes Array(job["runs-on"]), "self-hosted", path
        refute_equal "persistent-macos", job["environment"], path
      end
    end
  end

  def test_required_gate_rejects_missing_failed_skipped_or_cancelled_shards
    gate = @jobs.fetch("required")
    assert_equal "ci-required", gate.fetch("name")
    assert_equal "${{ always() }}", gate.fetch("if")
    assert_equal %w[cli linux mac_pr_native mac_package approval_storage_linux], gate.fetch("needs")
    step = gate.fetch("steps").first
    baseline = step.fetch("env").transform_values { "success" }
    _, status = Open3.capture2e(baseline, "bash", "-c", step.fetch("run"))
    assert status.success?
    baseline.each_key do |key|
      %w[failure skipped cancelled missing].each do |result|
        _, status = Open3.capture2e(baseline.merge(key => result), "bash", "-c", step.fetch("run"))
        refute status.success?, "#{key}=#{result} falsely passed"
      end
    end
    assert_includes commands("cli"), "unittest discover -s scripts/tests -p 'test_*.py'"
  end
end
