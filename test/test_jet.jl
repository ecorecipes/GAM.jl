using GAM
using JET
using Test

@testset "JET static analysis" begin
    rep = JET.report_package(
        GAM;
        target_modules = (GAM,),
        toplevel_logger = nothing,
    )
    reports = JET.get_reports(rep)
    # Non-regression ratchet against the December 2026 baseline (111 reports);
    # lower this ceiling as existing union-split reports are resolved.
    @test length(reports) <= 111
    @test_broken isempty(reports)
end
